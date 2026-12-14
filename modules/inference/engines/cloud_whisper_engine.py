"""Multi-provider cloud Whisper cascade with a local-hardware fallback.

Providers are tried in ``CLOUD_WHISPER_ORDER`` (default: Groq whisper-large-v3, then NVIDIA
NIM whisper-large-v3, then Groq turbo, Cloudflare and HF Inference). A provider that is not
configured is skipped; one that fails is put on cooldown and the next one is tried. When
every cloud provider is exhausted the request runs locally -- IntelWhisperEngine on an Intel
GPU/NPU unit, Faster-Whisper on the CPU otherwise.
"""

import base64
import logging
import os
import time
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import requests

from modules.inference.engines import nemo_chunking
from modules.inference.engines.base import BaseASREngine, InferenceInfo, SegmentWrapper
from modules.inference.engines.nvidia_nim_engine import NvidiaNimWhisperEngine, _encode_wav_bytes

log = logging.getLogger(__name__)

PROVIDER_GROQ = "groq"
PROVIDER_NIM = "nvidia-nim"
PROVIDER_GROQ_TURBO = "groq-turbo"
PROVIDER_CLOUDFLARE = "cloudflare"
PROVIDER_HF = "hf-inference"

SUPPORTED_PROVIDERS = (PROVIDER_GROQ, PROVIDER_NIM, PROVIDER_GROQ_TURBO, PROVIDER_CLOUDFLARE, PROVIDER_HF)

#: Groq whisper-large-v3 first, NVIDIA NIM whisper-large-v3 second, then the rest.
DEFAULT_CLOUD_ORDER = ",".join(SUPPORTED_PROVIDERS)
DEFAULT_COOLDOWN_SEC = 60.0
#: Groq accepts large files (25 MB on the free tier); 600 s of 16 kHz 16-bit mono is ~19 MB.
GROQ_MAX_CHUNK_SEC = 600.0
#: Whisper's native window, the safe bound for every other provider.
DEFAULT_MAX_CHUNK_SEC = 28.0
HTTP_TIMEOUT_SEC = 120

_GROQ_BASE_URL = "https://api.groq.com/openai/v1/audio"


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


#: OpenAI-compatible verbose_json (Groq) reports the language by name ("english"); the
#: pipeline expects ISO codes. Covers the common set; openai-whisper's table is used if present.
_LANGUAGE_NAME_TO_CODE = {
    "english": "en", "chinese": "zh", "german": "de", "spanish": "es", "russian": "ru", "korean": "ko",
    "french": "fr", "japanese": "ja", "portuguese": "pt", "turkish": "tr", "polish": "pl", "catalan": "ca",
    "dutch": "nl", "arabic": "ar", "swedish": "sv", "italian": "it", "indonesian": "id", "hindi": "hi",
    "finnish": "fi", "vietnamese": "vi", "hebrew": "he", "ukrainian": "uk", "greek": "el", "malay": "ms",
    "czech": "cs", "romanian": "ro", "danish": "da", "hungarian": "hu", "tamil": "ta", "norwegian": "no",
    "thai": "th", "urdu": "ur", "croatian": "hr", "bulgarian": "bg", "lithuanian": "lt", "latin": "la",
    "slovak": "sk", "persian": "fa", "latvian": "lv", "bengali": "bn", "serbian": "sr", "slovenian": "sl",
    "estonian": "et", "tagalog": "tl", "filipino": "tl",
}


def normalize_language(lang: Optional[str]) -> str:
    """ISO-639-1 code for ``lang``, whether given as a code or a Whisper language name."""
    value = str(lang or "").strip().lower().replace("_", "-")
    if "-" in value and len(value.split("-", 1)[0]) in (2, 3):  # BCP-47 from NIM, e.g. "en-US"
        value = value.split("-", 1)[0]
    if len(value) <= 3:
        return value
    if value in _LANGUAGE_NAME_TO_CODE:
        return _LANGUAGE_NAME_TO_CODE[value]
    try:
        from whisper.tokenizer import TO_LANGUAGE_CODE  # optional dependency

        return TO_LANGUAGE_CODE.get(value, value)
    except ImportError:
        return value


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

        self.cloudflare_api_key = os.getenv("CLOUDFLARE_API_KEY", "")
        self.cloudflare_account_id = os.getenv("CLOUDFLARE_ACCOUNT_ID", "")
        self.cloudflare_model = os.getenv("CLOUDFLARE_WHISPER_MODEL", "@cf/openai/whisper-large-v3-turbo")

        self.hf_token = os.getenv("HF_TOKEN", "")
        self.hf_model = os.getenv("HF_WHISPER_MODEL", "openai/whisper-large-v3")

        self.cooldown_sec = _env_float("CLOUD_WHISPER_COOLDOWN_SEC", DEFAULT_COOLDOWN_SEC)
        self.max_chunk_sec = _env_float("CLOUD_WHISPER_MAX_CHUNK_SEC", DEFAULT_MAX_CHUNK_SEC, minimum=1.0)
        self.groq_max_chunk_sec = _env_float("GROQ_MAX_CHUNK_SEC", GROQ_MAX_CHUNK_SEC, minimum=1.0)
        # Monotonic deadline per provider; absent means ready (zero watermark).
        self._cooldowns: Dict[str, float] = {}

        self._fallback_engine: Optional[BaseASREngine] = None
        self._nim_engine: Optional[NvidiaNimWhisperEngine] = None

    # ------------------------------------------------------------------ readiness
    def _is_configured(self, provider: str) -> bool:
        if provider in (PROVIDER_GROQ, PROVIDER_GROQ_TURBO):
            return bool(self.groq_api_key)
        if provider == PROVIDER_NIM:
            return bool(self.nvidia_api_key)
        if provider == PROVIDER_CLOUDFLARE:
            return bool(self.cloudflare_api_key and self.cloudflare_account_id)
        if provider == PROVIDER_HF:
            return bool(self.hf_token)
        return False

    def _supports_task(self, provider: str, task: str) -> bool:
        # Groq's translations endpoint serves only whisper-large-v3, not the turbo model.
        return not (task == "translate" and provider == PROVIDER_GROQ_TURBO)

    def _is_ready(self, provider: str) -> bool:
        if not self._is_configured(provider):
            return False
        return time.monotonic() >= self._cooldowns.get(provider, 0.0)

    def _cool_down(self, provider: str, exc: Exception, what: str) -> None:
        """Bench ``provider``, honouring an HTTP Retry-After when it asks for longer."""
        delay = self.cooldown_sec
        response = getattr(exc, "response", None)
        retry_after = getattr(response, "headers", {}).get("Retry-After") if response is not None else None
        if retry_after:
            try:
                delay = max(delay, float(retry_after))
            except ValueError:
                pass
        self._cooldowns[provider] = time.monotonic() + delay
        log.warning("Cloud provider %s failed during %s (%s); cooling down for %.1fs.", provider, what, exc, delay)

    def _ready_providers(self, task: str) -> List[str]:
        return [p for p in self.order if self._is_ready(p) and self._supports_task(p, task)]

    # ------------------------------------------------------------------ fallback
    def _get_fallback(self) -> BaseASREngine:
        if self._fallback_engine is not None:
            return self._fallback_engine
        if str(self.device).upper().startswith(("GPU", "NPU")):
            from modules.inference.engines.intel_engine import IntelWhisperEngine

            log.info("[CloudWhisper] Cloud providers exhausted; loading IntelWhisperEngine on %s.", self.device)
            self._fallback_engine = IntelWhisperEngine(self.model_id, device=self.device)
        else:
            from modules.inference.engines.faster_whisper_engine import FasterWhisperEngine

            log.info("[CloudWhisper] Cloud providers exhausted; loading FasterWhisperEngine on CPU.")
            self._fallback_engine = FasterWhisperEngine(self.model_id, device="cpu", compute_type="int8")
        return self._fallback_engine

    # ------------------------------------------------------------------ providers
    @staticmethod
    def _segments_from_payload(payload: dict, offset: float, chunk_dur: float) -> List[SegmentWrapper]:
        segments = [
            SegmentWrapper(start=float(s["start"]) + offset, end=float(s["end"]) + offset, text=str(s.get("text", "")).strip())
            for s in payload.get("segments") or []
            if str(s.get("text", "")).strip()
        ]
        text = str(payload.get("text") or "").strip()
        if not segments and text:
            segments.append(SegmentWrapper(start=offset, end=offset + float(payload.get("duration") or chunk_dur), text=text))
        return segments

    def _transcribe_groq_model(self, model: str, wav_bytes: bytes, language, task, offset, chunk_dur):
        endpoint = "translations" if task == "translate" else "transcriptions"
        data = {"model": model, "response_format": "verbose_json", "temperature": "0"}
        if language and task != "translate":
            data["language"] = language
        resp = requests.post(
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
        if self._nim_engine is None:
            self._nim_engine = NvidiaNimWhisperEngine(self.model_id, device=self.device)
        self._nim_engine._init_nim()  # raises RuntimeError when riva.client is absent
        import riva.client

        config = riva.client.RecognitionConfig(
            language_code=(language or "multi"),
            max_alternatives=1,
            enable_automatic_punctuation=True,
            custom_configuration=("task:translate" if task == "translate" else ""),
        )
        resp = self._nim_engine._asr_service.offline_recognize(wav_bytes, config)
        detected = language or ""
        segments: List[SegmentWrapper] = []
        if resp and resp.results and resp.results[0].alternatives:
            alt = resp.results[0].alternatives[0]
            if not language and getattr(alt, "language_code", ""):
                detected = alt.language_code
            text = (alt.transcript or "").strip()
            if text:
                segments.append(SegmentWrapper(start=offset, end=offset + chunk_dur, text=text))
        return segments, detected

    def _transcribe_cloudflare(self, wav_bytes, *, language, task, offset, chunk_dur):
        url = f"https://api.cloudflare.com/client/v4/accounts/{self.cloudflare_account_id}/ai/run/{self.cloudflare_model}"
        headers = {"Authorization": f"Bearer {self.cloudflare_api_key}"}
        if "turbo" in self.cloudflare_model.lower():
            body = {"audio": base64.b64encode(wav_bytes).decode("ascii"), "task": task}
            if language:
                body["language"] = language
            resp = requests.post(url, headers=headers, json=body, timeout=HTTP_TIMEOUT_SEC)
        else:
            headers["Content-Type"] = "application/octet-stream"
            resp = requests.post(url, headers=headers, data=wav_bytes, timeout=HTTP_TIMEOUT_SEC)
        resp.raise_for_status()
        result = resp.json().get("result") or {}
        lang = (result.get("transcription_info") or {}).get("language") or result.get("language")
        return self._segments_from_payload(result, offset, chunk_dur), lang or language or ""

    def _transcribe_hf_inference(self, wav_bytes, *, language, task, offset, chunk_dur):
        resp = requests.post(
            f"https://router.huggingface.co/hf-inference/models/{self.hf_model}",
            headers={"Authorization": f"Bearer {self.hf_token}", "Content-Type": "audio/wav"},
            data=wav_bytes,
            timeout=HTTP_TIMEOUT_SEC,
        )
        resp.raise_for_status()
        payload = resp.json()
        text = str(payload.get("text") or "").strip()
        segments = [SegmentWrapper(start=offset, end=offset + chunk_dur, text=text)] if text else []
        return segments, payload.get("language") or language or ""

    def _call(self, provider: str, wav_bytes: bytes, *, language, task, offset, chunk_dur):
        handler = {
            PROVIDER_GROQ: self._transcribe_groq,
            PROVIDER_NIM: self._transcribe_nvidia_nim,
            PROVIDER_GROQ_TURBO: self._transcribe_groq_turbo,
            PROVIDER_CLOUDFLARE: self._transcribe_cloudflare,
            PROVIDER_HF: self._transcribe_hf_inference,
        }.get(provider)
        if handler is None:
            raise RuntimeError(f"Unsupported provider: {provider}")
        segments, lang = handler(wav_bytes, language=language, task=task, offset=offset, chunk_dur=chunk_dur)
        return segments, normalize_language(lang)

    # ------------------------------------------------------------------ public API
    def _max_chunk_for(self, provider: str) -> float:
        return self.groq_max_chunk_sec if provider in (PROVIDER_GROQ, PROVIDER_GROQ_TURBO) else self.max_chunk_sec

    def _transcribe_with(self, provider: str, audio: np.ndarray, *, language, task, vad_filter, kwargs):
        # Groq takes long windows, so its own VAD pass is skipped; caller clips are still honoured.
        is_groq = provider in (PROVIDER_GROQ, PROVIDER_GROQ_TURBO)
        plan = nemo_chunking.plan(
            audio,
            clip_timestamps=kwargs.get("clip_timestamps"),
            vad_filter=(False if is_groq else vad_filter),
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
        if providers:
            audio = nemo_chunking.decode(audio_path)
            duration = len(audio) / nemo_chunking.SAMPLE_RATE
            for provider in providers:
                try:
                    segments, detected = self._transcribe_with(
                        provider, audio, language=language, task=task, vad_filter=vad_filter, kwargs=kwargs
                    )
                except Exception as exc:  # noqa: BLE001 -- any provider failure moves the cascade on
                    self._cool_down(provider, exc, "transcription")
                    continue
                final_lang = detected or language or ""
                log.info("[CloudWhisper] Transcribed via %s (%d segments).", provider, len(segments))
                info = InferenceInfo(
                    language=final_lang,
                    language_probability=1.0,
                    duration=duration,
                    all_language_probs=[(final_lang, 1.0)],
                )
                return iter(segments), info

        return self._get_fallback().transcribe(
            audio_path,
            language=language,
            task=task,
            initial_prompt=initial_prompt,
            vad_filter=vad_filter,
            word_timestamps=word_timestamps,
            **kwargs,
        )

    def detect_language(self, audio) -> Tuple[str, float, List[Tuple[str, float]]]:
        """Detect language on the first <=28 s via the first ready provider, else locally."""
        providers = self._ready_providers("transcribe")
        if providers:
            samples = nemo_chunking.decode(audio)
            head = samples[: int(DEFAULT_MAX_CHUNK_SEC * nemo_chunking.SAMPLE_RATE)]
            if head.size:
                wav_bytes = _encode_wav_bytes(head, nemo_chunking.SAMPLE_RATE)
                chunk_dur = head.size / nemo_chunking.SAMPLE_RATE
                for provider in providers:
                    try:
                        _, lang = self._call(provider, wav_bytes, language=None, task="transcribe", offset=0.0, chunk_dur=chunk_dur)
                    except Exception as exc:  # noqa: BLE001
                        self._cool_down(provider, exc, "language detection")
                        continue
                    if lang:
                        return lang, 1.0, [(lang, 1.0)]
        return self._get_fallback().detect_language(audio)

    def unload(self) -> None:
        if self._nim_engine is not None:
            try:
                self._nim_engine.unload()
            finally:
                self._nim_engine = None
        if self._fallback_engine is not None:
            try:
                self._fallback_engine.unload()
            finally:
                self._fallback_engine = None
