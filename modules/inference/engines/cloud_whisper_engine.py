"""Multi-provider cloud Whisper cascade with a local-hardware fallback.

Providers are tried in ``CLOUD_WHISPER_ORDER`` (default: Groq whisper-large-v3, then NVIDIA
NIM whisper-large-v3, then Groq turbo, Cloudflare and HF Inference). A provider that is not
configured is skipped; one that fails is put on cooldown and the next one is tried. When
every cloud provider is exhausted the request runs locally -- IntelWhisperEngine on an Intel
GPU/NPU unit, the unit's GPU engine on CUDA/AMD, Faster-Whisper on the CPU otherwise (routing
in ``cloud_local_fallback``).

Cooldowns and live activity (``active_provider`` / ``local_fallback_active``) live in the
process-wide ``cloud_provider_state`` registry, shared by every engine instance -- pooled
per-unit engines, the cloud-only priority detector and the dashboard probes -- and, with
``ASR_ISOLATE_ENGINES``, published across worker processes. One instance is safe to use from
several threads at once: registry updates are locked and refcounted, each thread gets its own
HTTP session, and lazily-built shared resources are created under the engine lock.
"""

import base64
import io
import logging
import os
import threading
import time
import wave
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import requests

from modules.inference.engines import cloud_local_fallback, cloud_request_policy, nemo_chunking
from modules.inference.engines import cloud_provider_state as shared_state
from modules.inference.engines.base import BaseASREngine, InferenceInfo, SegmentWrapper
from modules.inference.engines.cloud_language import normalize_language
from modules.inference.engines.nim_client import DEFAULT_NIM_FUNCTION_ID, DEFAULT_NIM_URI, NIM_MODEL_NAME, NimClient

#: Re-exported: callers and tests import these from this module.
__all__ = [
    "CloudProvidersUnavailable",
    "CloudWhisperEngine",
    "DEFAULT_NIM_FUNCTION_ID",
    "DEFAULT_NIM_URI",
    "NIM_MODEL_NAME",
    "NimClient",
    "build_local_fallback",
    "normalize_language",
    "parse_order",
]

log = logging.getLogger(__name__)

PROVIDER_GROQ = "groq"
PROVIDER_NIM = "nvidia-nim"
PROVIDER_GROQ_TURBO = "groq-turbo"
PROVIDER_CLOUDFLARE = "cloudflare"
PROVIDER_HF = "hf-inference"

SUPPORTED_PROVIDERS = (PROVIDER_GROQ, PROVIDER_NIM, PROVIDER_GROQ_TURBO, PROVIDER_CLOUDFLARE, PROVIDER_HF)
_GROQ_PROVIDERS = (PROVIDER_GROQ, PROVIDER_GROQ_TURBO)

#: Groq whisper-large-v3 first, NVIDIA NIM whisper-large-v3 second, then the rest.
DEFAULT_CLOUD_ORDER = ",".join(SUPPORTED_PROVIDERS)
DEFAULT_COOLDOWN_SEC = 60.0
#: Groq accepts large files (25 MB on the free tier); 600 s of 16 kHz 16-bit mono is ~19 MB.
GROQ_MAX_CHUNK_SEC = 600.0
#: Whisper's native window, the safe bound for every other provider.
DEFAULT_MAX_CHUNK_SEC = 28.0
HTTP_TIMEOUT_SEC = 120
#: A loaded local fallback engine is released after this long unused once the cloud serves
#: again, so a short provider outage does not pin a GPU model until the global idle purge.
DEFAULT_FALLBACK_IDLE_SEC = 300.0

_GROQ_BASE_URL = "https://api.groq.com/openai/v1/audio"

# Deliberately broad handlers catch through this name: inline lint disables are banned.
_ANY_EXCEPTION: Tuple[type, ...] = (Exception,)


class CloudProvidersUnavailable(Exception):
    """Every cloud provider is unconfigured, cooling down, or failed for this request.

    Deliberately a direct Exception subclass, not RuntimeError: pipeline code catches
    RuntimeError/OSError/ValueError to degrade gracefully *on the same engine*, and this
    signal must instead escape to the caller so it can schedule the local fallback on a
    properly acquired hardware unit.
    """

    #: Recognised by language_detection_core without an import (that would close a cycle).
    IS_CLOUD_UNAVAILABLE = True


def _env_float(name: str, default: float, minimum: float = 0.0) -> float:
    """``float(env[name])`` clamped to ``minimum``; a malformed value logs and uses ``default``."""
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return max(minimum, float(raw))
    except ValueError:
        log.warning("Invalid %s=%r; using %.1f.", name, raw, default)
        return default


def _encode_wav_bytes(samples: np.ndarray, sample_rate: int = nemo_chunking.SAMPLE_RATE) -> bytes:
    """Encode mono float32 samples (-1.0..1.0) as 16-bit PCM WAV bytes (NaN/inf -> 0)."""
    clean = np.clip(np.nan_to_num(np.asarray(samples, dtype=np.float32), nan=0.0, posinf=1.0, neginf=-1.0), -1.0, 1.0)
    pcm = (clean * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def parse_order(raw: Optional[str]) -> List[str]:
    """Normalise a comma-separated provider list: lower-cased, de-duplicated, unknowns dropped."""
    order: List[str] = []
    for item in (raw or "").split(","):
        name = item.strip().lower()
        if not name or name in order:
            continue
        if name not in SUPPORTED_PROVIDERS:
            log.warning("Ignoring unknown cloud Whisper provider %r (supported: %s).", name, ", ".join(SUPPORTED_PROVIDERS))
            continue
        order.append(name)
    return order


def build_local_fallback(model_id: str, device: Any) -> BaseASREngine:
    """The local engine a cloud engine degrades to on the unit ``device`` (see cloud_local_fallback)."""
    return cloud_local_fallback.build_local_fallback(model_id, device)


class CloudWhisperEngine(BaseASREngine):
    """Whisper-Pro-ASR engine that cascades through cloud providers, then local hardware."""

    def __init__(self, model_id: str, device: str = "GPU", provider: Optional[str] = None) -> None:
        self.model_id = model_id
        self.device = device

        # An explicit provider (single or comma list) wins over CLOUD_WHISPER_ORDER.
        raw_order = provider if provider else os.getenv("CLOUD_WHISPER_ORDER", DEFAULT_CLOUD_ORDER)
        self.order: List[str] = parse_order(raw_order)
        if not self.order:
            log.warning("No valid cloud Whisper providers in %r; requests will run locally.", raw_order)

        self.groq_api_key = os.getenv("GROQ_API_KEY", "")
        self.groq_model = os.getenv("GROQ_WHISPER_MODEL", "whisper-large-v3")
        self.groq_turbo_model = os.getenv("GROQ_TURBO_WHISPER_MODEL", "whisper-large-v3-turbo")

        self.nvidia_api_key = os.getenv("NVIDIA_API_KEY", "")
        self.nim_uri = os.getenv("NVIDIA_NIM_URI", DEFAULT_NIM_URI)
        self.nim_function_id = os.getenv("NVIDIA_NIM_FUNCTION_ID", DEFAULT_NIM_FUNCTION_ID)

        self.cloudflare_api_key = os.getenv("CLOUDFLARE_API_KEY", "")
        self.cloudflare_account_id = os.getenv("CLOUDFLARE_ACCOUNT_ID", "")
        self.cloudflare_model = os.getenv("CLOUDFLARE_WHISPER_MODEL", "@cf/openai/whisper-large-v3-turbo")

        self.hf_token = os.getenv("HF_TOKEN", "")
        self.hf_model = os.getenv("HF_WHISPER_MODEL", "openai/whisper-large-v3")

        self.cooldown_sec = _env_float("CLOUD_WHISPER_COOLDOWN_SEC", DEFAULT_COOLDOWN_SEC)
        self.max_chunk_sec = _env_float("CLOUD_WHISPER_MAX_CHUNK_SEC", DEFAULT_MAX_CHUNK_SEC, minimum=1.0)
        self.groq_max_chunk_sec = _env_float("GROQ_MAX_CHUNK_SEC", GROQ_MAX_CHUNK_SEC, minimum=1.0)
        self.fallback_idle_sec = _env_float("CLOUD_FALLBACK_IDLE_SEC", DEFAULT_FALLBACK_IDLE_SEC)
        #: Key this engine's live activity is recorded under in the shared registry: the unit
        #: id for pooled engines; cloud_detection overrides it so detection is not attributed
        #: to a unit's transcription slot.
        self.activity_key: str = str(device)

        # Guards lazily-built resources (fallback engine, NIM client, session list) and the
        # fallback bookkeeping; never held across a network call or a model decode.
        self._lock = threading.Lock()
        self._fallback_engine: Optional[BaseASREngine] = None
        self._fallback_inflight = 0
        self._fallback_last_used = 0.0
        self._nim: Optional[NimClient] = None
        # requests.Session is not documented as thread-safe: one per calling thread.
        self._thread_local = threading.local()
        self._sessions: List[requests.Session] = []

    # ------------------------------------------------------------------ live state
    @property
    def active_provider(self) -> Optional[str]:
        """Provider serving a request on this engine's unit right now (busiest first), or None."""
        providers = shared_state.active_providers(self.activity_key)
        return providers[0] if providers else None

    @property
    def local_fallback_active(self) -> bool:
        """True while any request on this engine's unit is served by the local fallback engine."""
        return shared_state.fallback_active(self.activity_key)

    def cloud_state(self) -> Dict[str, Any]:
        """Live cloud state for telemetry: active providers, cooldowns, local fallback."""
        return {
            "active_providers": shared_state.active_providers(self.activity_key),
            "cooldowns": {p: round(self.cooldown_remaining(p), 1) for p in self.order},
            "local_fallback": self.local_fallback_active,
            "fallback_loaded": self._fallback_engine is not None,
        }

    # ------------------------------------------------------------------ readiness
    def _is_configured(self, provider: str) -> bool:
        if provider in _GROQ_PROVIDERS:
            return bool(self.groq_api_key)
        if provider == PROVIDER_NIM:
            return bool(self.nvidia_api_key)
        if provider == PROVIDER_CLOUDFLARE:
            return bool(self.cloudflare_api_key and self.cloudflare_account_id)
        if provider == PROVIDER_HF:
            return bool(self.hf_token)
        return False

    @staticmethod
    def _supports_task(provider: str, task: str) -> bool:
        # Groq's translations endpoint serves only whisper-large-v3, not the turbo model.
        return not (task == "translate" and provider == PROVIDER_GROQ_TURBO)

    def _is_ready(self, provider: str) -> bool:
        if not self._is_configured(provider):
            return False
        return not shared_state.is_cooling(provider)

    @staticmethod
    def cooldown_remaining(provider: str) -> float:
        return shared_state.cooldown_remaining(provider)

    def provider_model(self, provider: str) -> str:
        return {
            PROVIDER_GROQ: self.groq_model,
            PROVIDER_GROQ_TURBO: self.groq_turbo_model,
            PROVIDER_NIM: NIM_MODEL_NAME,
            PROVIDER_CLOUDFLARE: self.cloudflare_model,
            PROVIDER_HF: self.hf_model,
        }.get(provider, "")

    def _cool_down(self, provider: str, exc: Exception, what: str) -> None:
        """Bench ``provider``, honouring an HTTP Retry-After when it asks for longer."""
        delay = self.cooldown_sec
        headers = getattr(getattr(exc, "response", None), "headers", None) or {}
        retry_after = headers.get("Retry-After")
        if retry_after:
            try:
                delay = max(delay, float(retry_after))
            except (TypeError, ValueError):
                pass
        shared_state.set_cooldown(provider, delay)
        log.warning("Cloud provider %s failed during %s (%s); cooling down for %.1fs.", provider, what, exc, delay)

    def _ready_providers(self, task: str) -> List[str]:
        # PRIVACY_MODE or a per-request local_only: no provider is "ready", so every path
        # takes the local fallback and the audio never leaves the host.
        if cloud_request_policy.is_local_only():
            return []
        return [p for p in self.order if self._is_ready(p) and self._supports_task(p, task)]

    # ------------------------------------------------------------------ shared resources
    def _get_fallback(self) -> BaseASREngine:
        # Built under the lock so two threads falling back together load one model, not two.
        with self._lock:
            if self._fallback_engine is None:
                self._fallback_engine = build_local_fallback(self.model_id, self.device)
                shared_state.set_fallback_loaded(self.activity_key, True)
            return self._fallback_engine

    def _http(self) -> requests.Session:
        """A pooled HTTPS session for the calling thread (keep-alive across its chunks)."""
        session = getattr(self._thread_local, "session", None)
        if session is None:
            session = requests.Session()
            self._thread_local.session = session
            with self._lock:
                self._sessions.append(session)
        return session

    def _nim_client(self) -> NimClient:
        with self._lock:
            if self._nim is None:
                self._nim = NimClient(self.nvidia_api_key, self.nim_uri, self.nim_function_id)
            return self._nim

    # ------------------------------------------------------------------ providers
    @staticmethod
    def _segments_from_payload(payload: dict, offset: float, chunk_dur: float) -> List[SegmentWrapper]:
        segments = []
        for s in payload.get("segments") or []:
            text = str(s.get("text", "")).strip()
            if not text:
                continue
            start = float(s.get("start") or 0.0)
            end = float(s.get("end") if s.get("end") is not None else chunk_dur)
            segments.append(SegmentWrapper(start=start + offset, end=end + offset, text=text))
        text = str(payload.get("text") or "").strip()
        if not segments and text:
            segments.append(SegmentWrapper(start=offset, end=offset + float(payload.get("duration") or chunk_dur), text=text))
        return segments

    def _transcribe_groq_model(self, model: str, wav_bytes: bytes, language, task, offset, chunk_dur):
        endpoint = "translations" if task == "translate" else "transcriptions"
        data = {"model": model, "response_format": "verbose_json", "temperature": "0"}
        if language and task != "translate":
            data["language"] = language
        resp = self._http().post(
            f"{_GROQ_BASE_URL}/{endpoint}",
            headers={"Authorization": f"Bearer {self.groq_api_key}"},
            files={"file": ("audio.wav", wav_bytes, "audio/wav")},
            data=data,
            timeout=HTTP_TIMEOUT_SEC,
        )
        resp.raise_for_status()
        payload = resp.json()
        return self._segments_from_payload(payload, offset, chunk_dur), payload.get("language") or language or ""

    def _transcribe_groq(self, wav_bytes, *, language, task, offset, chunk_dur):
        return self._transcribe_groq_model(self.groq_model, wav_bytes, language, task, offset, chunk_dur)

    def _transcribe_groq_turbo(self, wav_bytes, *, language, task, offset, chunk_dur):
        return self._transcribe_groq_model(self.groq_turbo_model, wav_bytes, language, task, offset, chunk_dur)

    def _transcribe_nvidia_nim(self, wav_bytes, *, language, task, offset, chunk_dur):
        # NIM wants a BCP-47-ish code or "multi"; a malformed caller language must not reach it.
        text, detected = self._nim_client().recognize(wav_bytes, language=normalize_language(language), task=task)
        segments = [SegmentWrapper(start=offset, end=offset + chunk_dur, text=text)] if text else []
        return segments, (language or detected or "")

    def _transcribe_cloudflare(self, wav_bytes, *, language, task, offset, chunk_dur):
        url = f"https://api.cloudflare.com/client/v4/accounts/{self.cloudflare_account_id}/ai/run/{self.cloudflare_model}"
        headers = {"Authorization": f"Bearer {self.cloudflare_api_key}"}
        if "turbo" in self.cloudflare_model.lower():
            body = {"audio": base64.b64encode(wav_bytes).decode("ascii"), "task": task}
            if language:
                body["language"] = language
            resp = self._http().post(url, headers=headers, json=body, timeout=HTTP_TIMEOUT_SEC)
        else:
            headers["Content-Type"] = "application/octet-stream"
            resp = self._http().post(url, headers=headers, data=wav_bytes, timeout=HTTP_TIMEOUT_SEC)
        resp.raise_for_status()
        result = resp.json().get("result") or {}
        lang = (result.get("transcription_info") or {}).get("language") or result.get("language")
        return self._segments_from_payload(result, offset, chunk_dur), lang or language or ""

    def _transcribe_hf_inference(self, wav_bytes, *, language, task, offset, chunk_dur):
        resp = self._http().post(
            f"https://router.huggingface.co/hf-inference/models/{self.hf_model}",
            headers={"Authorization": f"Bearer {self.hf_token}", "Content-Type": "audio/wav"},
            data=wav_bytes,
            timeout=HTTP_TIMEOUT_SEC,
        )
        resp.raise_for_status()
        payload = resp.json()
        if not isinstance(payload, dict):
            raise RuntimeError(f"Unexpected HF Inference payload type {type(payload).__name__}")
        text = str(payload.get("text") or "").strip()
        segments = [SegmentWrapper(start=offset, end=offset + chunk_dur, text=text)] if text else []
        return segments, payload.get("language") or language or ""

    _HANDLERS = {
        PROVIDER_GROQ: "_transcribe_groq",
        PROVIDER_NIM: "_transcribe_nvidia_nim",
        PROVIDER_GROQ_TURBO: "_transcribe_groq_turbo",
        PROVIDER_CLOUDFLARE: "_transcribe_cloudflare",
        PROVIDER_HF: "_transcribe_hf_inference",
    }

    def _call(self, provider: str, wav_bytes: bytes, *, language, task, offset, chunk_dur):
        name = self._HANDLERS.get(provider)
        if name is None:
            raise RuntimeError(f"Unsupported provider: {provider}")
        segments, lang = getattr(self, name)(wav_bytes, language=language, task=task, offset=offset, chunk_dur=chunk_dur)
        return segments, normalize_language(lang)

    # ------------------------------------------------------------------ public API
    def _max_chunk_for(self, provider: str) -> float:
        return self.groq_max_chunk_sec if provider in _GROQ_PROVIDERS else self.max_chunk_sec

    def _transcribe_with(self, provider: str, audio: np.ndarray, *, language, task, vad_filter, kwargs):
        # Groq takes long windows, so its own VAD pass is skipped; caller clips are still honoured.
        plan = nemo_chunking.plan(
            audio,
            clip_timestamps=kwargs.get("clip_timestamps"),
            vad_filter=(False if provider in _GROQ_PROVIDERS else vad_filter),
            vad_parameters=kwargs.get("vad_parameters"),
            max_sec=self._max_chunk_for(provider),
        )
        segments: List[SegmentWrapper] = []
        detected: Optional[str] = None
        sr = nemo_chunking.SAMPLE_RATE
        for start_sec, end_sec in plan:
            chunk = audio[int(start_sec * sr):int(end_sec * sr)]
            if chunk.size == 0:
                continue
            segs, lang = self._call(
                provider,
                _encode_wav_bytes(chunk, sr),
                language=language,
                task=task,
                offset=float(start_sec),
                chunk_dur=chunk.size / sr,
            )
            segments.extend(segs)
            detected = detected or lang
        return segments, detected

    def _run_local(self, method: str, *args, **kwargs):
        with self._lock:
            self._fallback_inflight += 1
        try:
            with shared_state.local_fallback(self.activity_key):
                return getattr(self._get_fallback(), method)(*args, **kwargs)
        finally:
            with self._lock:
                self._fallback_inflight -= 1
                self._fallback_last_used = time.monotonic()

    def release_idle_fallback(self) -> bool:
        """Unload the local fallback engine once it has sat unused for ``fallback_idle_sec``.

        Called after the cloud serves a request again. Never while a fallback request is in
        flight; the global MODEL_IDLE_TIMEOUT purge still unloads it via :meth:`unload`.
        """
        with self._lock:
            fallback = self._fallback_engine
            idle = time.monotonic() - self._fallback_last_used
            if fallback is None or self._fallback_inflight or idle < self.fallback_idle_sec:
                return False
            self._fallback_engine = None
        shared_state.set_fallback_loaded(self.activity_key, False)
        log.info("[CloudWhisper] Releasing idle local fallback engine on %s (%.0fs unused).", self.device, idle)
        fallback.unload()
        return True

    def transcribe(
        self,
        audio_path: str,
        *,
        language: Optional[str] = None,
        task: str = "transcribe",
        initial_prompt: Optional[str] = None,
        vad_filter: bool = True,
        word_timestamps: bool = False,
        **kwargs,
    ) -> Tuple[Iterable[SegmentWrapper], InferenceInfo]:
        providers = self._ready_providers(task)
        result = self._transcribe_cloud(providers, audio_path, language, task, vad_filter, kwargs) if providers else None
        if result is not None:
            return result
        return self._run_local(
            "transcribe",
            audio_path,
            language=language,
            task=task,
            initial_prompt=initial_prompt,
            vad_filter=vad_filter,
            word_timestamps=word_timestamps,
            **kwargs,
        )

    def _transcribe_cloud(self, providers, audio_path, language, task, vad_filter, kwargs):
        """Cascade over ``providers``; ``(segments, info)`` from the first that succeeds, else None."""
        audio = nemo_chunking.decode(audio_path)
        duration = len(audio) / nemo_chunking.SAMPLE_RATE
        for provider in providers:
            try:
                with shared_state.serving(self.activity_key, provider):
                    segments, detected = self._transcribe_with(
                        provider, audio, language=language, task=task, vad_filter=vad_filter, kwargs=kwargs
                    )
            except _ANY_EXCEPTION as exc:  # any provider failure moves the cascade on
                self._cool_down(provider, exc, "transcription")
                continue
            self.release_idle_fallback()
            final_lang = detected or language or ""
            log.info("[CloudWhisper] Transcribed via %s (%d segments).", provider, len(segments))
            info = InferenceInfo(
                language=final_lang,
                language_probability=1.0,
                duration=duration,
                all_language_probs=[(final_lang, 1.0)],
            )
            return iter(segments), info
        return None

    def has_ready_provider(self, task: str = "transcribe") -> bool:
        """Whether at least one configured, non-cooling provider can serve ``task`` right now."""
        return bool(self._ready_providers(task))

    def _detect_via_cloud(self, audio) -> Optional[Tuple[str, float, List[Tuple[str, float]]]]:
        """Cascade detection over ready providers on the first <=28 s.

        Returns the detected language, ``("", 0.0, [])`` when a provider answered but found no
        recognisable language (silence/music: an answer, not an outage), or None when no
        provider could answer at all.
        """
        providers = self._ready_providers("transcribe")
        if not providers:
            return None
        head = nemo_chunking.decode(audio)[: int(DEFAULT_MAX_CHUNK_SEC * nemo_chunking.SAMPLE_RATE)]
        if not head.size:
            return "", 0.0, []
        return self._detect_cascade(providers, _encode_wav_bytes(head, nemo_chunking.SAMPLE_RATE), head.size / nemo_chunking.SAMPLE_RATE)

    def _detect_cascade(self, providers, wav_bytes: bytes, chunk_dur: float):
        answered = False
        for provider in providers:
            lang = self._detect_with(provider, wav_bytes, chunk_dur)
            if lang:
                return lang, 1.0, [(lang, 1.0)]
            answered = answered or lang is not None
        return ("", 0.0, []) if answered else None

    def _detect_with(self, provider: str, wav_bytes: bytes, chunk_dur: float) -> Optional[str]:
        """One provider's language: a code, "" when it answered without one, None (+ cooldown) on failure."""
        try:
            # Bounded concurrency: montage voting fires one call per segment, and several
            # priority requests at once used to burst a provider into 429s.
            with shared_state.detection_slot(), shared_state.serving(self.activity_key, provider):
                _, lang = self._call(provider, wav_bytes, language=None, task="transcribe", offset=0.0, chunk_dur=chunk_dur)
            return lang or ""
        except _ANY_EXCEPTION as exc:  # any provider failure moves the cascade on
            self._cool_down(provider, exc, "language detection")
            return None

    def detect_language(self, audio) -> Tuple[str, float, List[Tuple[str, float]]]:
        """Detect language on the first <=28 s via the first ready provider, else locally."""
        result = self._detect_via_cloud(audio)
        if result is not None:
            return result
        return self._run_local("detect_language", audio)

    def detect_language_cloud_only(self, audio) -> Tuple[str, float, List[Tuple[str, float]]]:
        """Cloud cascade only: raises CloudProvidersUnavailable instead of touching local hardware.

        Used by priority language detection, which runs without holding a scheduler unit and
        must therefore never load the local fallback engine on the GPU/NPU/CPU itself.
        """
        result = self._detect_via_cloud(audio)
        if result is None:
            raise CloudProvidersUnavailable("No cloud Whisper provider could detect the language.")
        return result

    def unload(self) -> None:
        with self._lock:
            nim, self._nim = self._nim, None
            sessions, self._sessions = self._sessions, []
            fallback, self._fallback_engine = self._fallback_engine, None
        # Threads' cached references are dropped by replacing the holder: a closed session
        # must never be reused by a later request on the same thread.
        self._thread_local = threading.local()
        if nim is not None:
            nim.close()
        for session in sessions:
            session.close()
        if fallback is not None:
            shared_state.set_fallback_loaded(self.activity_key, False)
            fallback.unload()
