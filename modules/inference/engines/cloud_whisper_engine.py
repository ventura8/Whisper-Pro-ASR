import os
import time
import base64
import logging
from typing import List, Tuple, Optional, Dict, Iterable

import requests

from modules.core import utils
from modules.inference.engines import nemo_chunking
from modules.inference.engines.base import BaseASREngine, InferenceInfo, SegmentWrapper
from modules.inference.engines.nvidia_nim_engine import NvidiaNimWhisperEngine, _encode_wav_bytes

log = logging.getLogger(__name__)


class CloudWhisperEngine(BaseASREngine):
    """
    WhisperâProâASR engine that tries a list of cloud providers in order,
    falling back to a local Intel/Faster Whisper implementation.
    """

    _SUPPORTED_PROVIDERS = ("groq", "nvidia-nim", "cloudflare", "hf-inference")

    def __init__(
        self,
        model_id: str,
        device: str = "GPU",
        provider: Optional[str] = None,
    ) -> None:
        self.model_id = model_id
        self.device = device
        # ------------------------------------------------------------------
        # Provider order handling
        # ------------------------------------------------------------------
        if provider:
            self.order: List[str] = [provider.lower()]
        else:
            env_order = os.getenv("CLOUD_WHISPER_ORDER", "groq,nvidia-nim,cloudflare,hf-inference")
            self.order = [p.strip().lower() for p in env_order.split(",") if p.strip()]

        # ------------------------------------------------------------------
        # Configuration from environment
        # ------------------------------------------------------------------
        self.groq_api_key = os.getenv("GROQ_API_KEY", "")
        self.groq_model = os.getenv("GROQ_WHISPER_MODEL", "whisper-large-v3")

        self.nvidia_api_key = os.getenv("NVIDIA_API_KEY", "")

        self.cloudflare_api_key = os.getenv("CLOUDFLARE_API_KEY", "")
        self.cloudflare_account_id = os.getenv("CLOUDFLARE_ACCOUNT_ID", "")
        self.cloudflare_model = os.getenv(
            "CLOUDFLARE_WHISPER_MODEL", "@cf/openai/whisper-large-v3-turbo"
        )

        self.hf_token = os.getenv("HF_TOKEN", "")
        self.hf_model = os.getenv("HF_WHISPER_MODEL", "openai/whisper-large-v3")

        self.cooldown_sec: float = float(os.getenv("CLOUD_WHISPER_COOLDOWN_SEC", "60.0"))
        self._cooldowns: Dict[str, float] = {}

        # Lazyâloaded fallback engines
        self._fallback_engine: Optional[BaseASREngine] = None
        self._nim_engine: Optional[NvidiaNimWhisperEngine] = None

    # ----------------------------------------------------------------------
    # Helper predicates
    # ----------------------------------------------------------------------
    def _is_configured(self, provider: str) -> bool:
        if provider == "groq":
            return bool(self.groq_api_key)
        if provider == "nvidia-nim":
            return bool(self.nvidia_api_key)
        if provider == "cloudflare":
            return bool(self.cloudflare_api_key and self.cloudflare_account_id)
        if provider == "hf-inference":
            return bool(self.hf_token)
        return False

    def _is_ready(self, provider: str) -> bool:
        if not self._is_configured(provider):
            return False
        ready_time = self._cooldowns.get(provider, 0.0)
        return time.monotonic() >= ready_time

    # ----------------------------------------------------------------------
    # Fallback engine selection
    # ----------------------------------------------------------------------
    def _get_fallback(self) -> BaseASREngine:
        if self._fallback_engine is not None:
            return self._fallback_engine

        dev = str(self.device).upper()
        if dev.startswith(("GPU", "NPU")):
            from modules.inference.engines.intel_engine import IntelWhisperEngine

            self._fallback_engine = IntelWhisperEngine(self.model_id, device=self.device)
        else:
            from modules.inference.engines.faster_whisper_engine import FasterWhisperEngine

            self._fallback_engine = FasterWhisperEngine(
                self.model_id, device="cpu", compute_type="int8"
            )
        return self._fallback_engine

    # ----------------------------------------------------------------------
    # Provider specific transcription helpers
    # ----------------------------------------------------------------------
    def _transcribe_groq(
        self,
        wav_bytes: bytes,
        *,
        language: Optional[str],
        task: str,
        offset: float,
    ) -> Tuple[List[SegmentWrapper], str]:
        url = "https://api.groq.com/openai/v1/audio/transcriptions"
        headers = {"Authorization": f"Bearer {self.groq_api_key}"}
        files = {"file": ("audio.wav", wav_bytes, "audio/wav")}
        data = {
            "model": self.groq_model,
            "response_format": "verbose_json",
        }
        if language:
            data["language"] = language
        if task == "translate":
            url = url.replace("/transcriptions", "/translations")

        resp = requests.post(url, headers=headers, files=files, data=data, timeout=120)
        resp.raise_for_status()
        payload = resp.json()

        segments = []
        for seg in payload.get("segments", []):
            start = seg["start"] + offset
            end = seg["end"] + offset
            text = seg["text"].strip()
            segments.append(SegmentWrapper(start=start, end=end, text=text))

        # Fallback when API returns no segment list
        if not segments and "text" in payload:
            segments.append(
                SegmentWrapper(start=offset, end=offset + payload.get("duration", 0.0), text=payload["text"])
            )

        detected_lang = payload.get("language", language or "")
        return segments, detected_lang

    def _transcribe_nvidia_nim(
        self,
        wav_bytes: bytes,
        *,
        language: Optional[str],
        task: str,
        offset: float,
    ) -> Tuple[List[SegmentWrapper], str]:
        if self._nim_engine is None:
            self._nim_engine = NvidiaNimWhisperEngine(self.model_id, device=self.device)
        self._nim_engine._init_nim()
        import riva.client

        config = riva.client.RecognitionConfig(
            language_code=(language or "multi"),
            max_alternatives=1,
            enable_automatic_punctuation=True,
            custom_configuration=("task:translate" if task == "translate" else ""),
        )
        resp = self._nim_engine._asr_service.offline_recognize(wav_bytes, config)
        wrapped: List[SegmentWrapper] = []
        detected_lang = language or ""
        if resp and resp.results and resp.results[0].alternatives:
            alt = resp.results[0].alternatives[0]
            text = (alt.transcript or "").strip()
            if not language and getattr(alt, "language_code", ""):
                detected_lang = alt.language_code
            if text:
                dur = max(0.0, (len(wav_bytes) - 44) / (nemo_chunking.SAMPLE_RATE * 2))
                wrapped.append(SegmentWrapper(start=offset, end=offset + dur, text=text))
        return wrapped, detected_lang

    def _transcribe_cloudflare(
        self,
        wav_bytes: bytes,
        *,
        language: Optional[str],
        task: str,
        offset: float,
    ) -> Tuple[List[SegmentWrapper], str]:
        acct = self.cloudflare_account_id
        model = self.cloudflare_model
        is_turbo = "turbo" in model.lower()
        url = f"https://api.cloudflare.com/client/v4/accounts/{acct}/ai/run/{model}"
        headers = {"Authorization": f"Bearer {self.cloudflare_api_key}"}

        if is_turbo:
            payload = {"audio": base64.b64encode(wav_bytes).decode("ascii")}
            if language:
                payload["language"] = language
            resp = requests.post(url, headers=headers, json=payload, timeout=120)
        else:
            # Nonâturbo models accept raw wav bytes
            headers["Content-Type"] = "application/octet-stream"
            resp = requests.post(url, headers=headers, data=wav_bytes, timeout=120)

        resp.raise_for_status()
        result = resp.json()
        # Cloudflare wraps the actual result under "result"
        result = result.get("result", {})

        segments = []
        if "segments" in result:
            for seg in result["segments"]:
                start = seg["start"] + offset
                end = seg["end"] + offset
                text = seg["text"].strip()
                segments.append(SegmentWrapper(start=start, end=end, text=text))
        elif "text" in result:
            segments.append(
                SegmentWrapper(start=offset, end=offset + result.get("duration", 0.0), text=result["text"])
            )

        detected_lang = result.get("language", language or "")
        return segments, detected_lang

    def _transcribe_hf_inference(
        self,
        wav_bytes: bytes,
        *,
        language: Optional[str],
        task: str,
        offset: float,
    ) -> Tuple[List[SegmentWrapper], str]:
        url = f"https://router.huggingface.co/hf-inference/models/{self.hf_model}"
        headers = {
            "Authorization": f"Bearer {self.hf_token}",
            "Content-Type": "audio/wav",
        }
        resp = requests.post(url, headers=headers, data=wav_bytes, timeout=120)
        resp.raise_for_status()
        payload = resp.json()

        text = payload.get("text", "")
        segments = [SegmentWrapper(start=offset, end=offset + len(wav_bytes) / nemo_chunking.SAMPLE_RATE, text=text)]
        detected_lang = payload.get("language", language or "")
        return segments, detected_lang

    # ----------------------------------------------------------------------
    # Public API
    # ----------------------------------------------------------------------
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
        # Decode once â utils provides a helper to turn raw PCM into wav bytes
        audio = nemo_chunking.decode(audio_path)
        duration = len(audio) / nemo_chunking.SAMPLE_RATE

        for provider in self.order:
            if not self._is_ready(provider):
                continue

            try:
                if provider == "groq":
                    plan = nemo_chunking.plan(
                        audio,
                        clip_timestamps=kwargs.get("clip_timestamps"),
                        vad_filter=False,
                        vad_parameters=kwargs.get("vad_parameters"),
                        max_sec=600.0,
                    )
                else:
                    plan = nemo_chunking.plan(
                        audio,
                        clip_timestamps=kwargs.get("clip_timestamps"),
                        vad_filter=vad_filter,
                        vad_parameters=kwargs.get("vad_parameters"),
                        max_sec=28.0,
                    )

                all_segments: List[SegmentWrapper] = []
                detected_lang: Optional[str] = None

                for start_sec, end_sec in plan:
                    start_idx = int(start_sec * nemo_chunking.SAMPLE_RATE)
                    end_idx = int(end_sec * nemo_chunking.SAMPLE_RATE)
                    chunk = audio[start_idx:end_idx]
                    if chunk.size == 0:
                        continue
                    wav_bytes = _encode_wav_bytes(chunk, nemo_chunking.SAMPLE_RATE)
                    offset_sec = start_sec

                    if provider == "groq":
                        segs, lang = self._transcribe_groq(
                            wav_bytes,
                            language=language,
                            task=task,
                            offset=offset_sec,
                        )
                    elif provider == "nvidia-nim":
                        segs, lang = self._transcribe_nvidia_nim(
                            wav_bytes,
                            language=language,
                            task=task,
                            offset=offset_sec,
                        )
                    elif provider == "cloudflare":
                        segs, lang = self._transcribe_cloudflare(
                            wav_bytes,
                            language=language,
                            task=task,
                            offset=offset_sec,
                        )
                    elif provider == "hf-inference":
                        segs, lang = self._transcribe_hf_inference(
                            wav_bytes,
                            language=language,
                            task=task,
                            offset=offset_sec,
                        )
                    else:
                        raise RuntimeError(f"Unsupported provider: {provider}")

                    all_segments.extend(segs)
                    if not detected_lang and lang:
                        detected_lang = lang

                # If no language detected, fall back to requested or empty string
                final_lang = detected_lang or (language or "")
                info = InferenceInfo(
                    language=final_lang,
                    language_probability=1.0,
                    duration=duration,
                    all_language_probs=[(final_lang, 1.0)],
                )
                return iter(all_segments), info

            except Exception as exc:  # noqa: BLE001
                # Put provider on cooldown and log
                self._cooldowns[provider] = time.monotonic() + self.cooldown_sec
                log.warning(
                    "Cloud provider %s failed (%s). Cooldown set for %.1f seconds.",
                    provider,
                    exc,
                    self.cooldown_sec,
                )
                continue

        # All cloud providers exhausted â use local fallback
        fallback = self._get_fallback()
        return fallback.transcribe(
            audio_path,
            language=language,
            task=task,
            initial_prompt=initial_prompt,
            vad_filter=vad_filter,
            word_timestamps=word_timestamps,
            **kwargs,
        )

    def detect_language(self, audio_path: str) -> str:
        """
        Detect language using the first ready cloud provider on a short slice.
        Falls back to the local engine if needed.
        """
        audio = nemo_chunking.decode(audio_path)
        # Use at most 28 seconds (the smallest window required by any provider)
        slice_sec = min(28.0, len(audio) / nemo_chunking.SAMPLE_RATE)
        slice_samples = int(slice_sec * nemo_chunking.SAMPLE_RATE)
        audio_slice = audio[:slice_samples]

        wav_bytes = _encode_wav_bytes(audio_slice, nemo_chunking.SAMPLE_RATE)

        for provider in self.order:
            if not self._is_ready(provider):
                continue
            try:
                if provider == "groq":
                    _, lang = self._transcribe_groq(
                        wav_bytes, language=None, task="transcribe", offset=0.0
                    )
                elif provider == "nvidia-nim":
                    _, lang = self._transcribe_nvidia_nim(
                        wav_bytes, language=None, task="transcribe", offset=0.0
                    )
                elif provider == "cloudflare":
                    _, lang = self._transcribe_cloudflare(
                        wav_bytes, language=None, task="transcribe", offset=0.0
                    )
                elif provider == "hf-inference":
                    _, lang = self._transcribe_hf_inference(
                        wav_bytes, language=None, task="transcribe", offset=0.0
                    )
                else:
                    continue

                if lang:
                    return lang, 1.0, [(lang, 1.0)]
            except Exception as exc:  # noqa: BLE001
                self._cooldowns[provider] = time.monotonic() + self.cooldown_sec
                log.warning(
                    "Language detection via %s failed (%s). Provider cooled down.",
                    provider,
                    exc,
                )
                continue

        # Fallback to local engine
        fallback = self._get_fallback()
        return fallback.detect_language(audio_path)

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