import os
import io
import time
import wave
import logging
from typing import Iterator, Optional, Tuple, List

import numpy as np

from modules.core import utils
from modules.inference.engines import nemo_chunking
from modules.inference.engines.base import BaseASREngine, InferenceInfo, SegmentWrapper

# Constants
DEFAULT_NIM_URI = "grpc.nvcf.nvidia.com:443"
DEFAULT_NIM_FUNCTION_ID = "b702f636-f60c-4a3d-a6f4-f3568c13bd7d"
DEFAULT_NIM_COOLDOWN_SEC = 60.0
DEFAULT_NIM_MAX_CHUNK_SEC = 28.0

logger = logging.getLogger(__name__)

def _encode_wav_bytes(samples: np.ndarray, sample_rate: int = nemo_chunking.SAMPLE_RATE) -> bytes:
    """
    Encode a mono float32 numpy array (-1.0 to 1.0) as 16-bit PCM WAV bytes.
    """
    samples = np.clip(samples, -1.0, 1.0)
    int_samples = (samples * 32767.0).astype(np.int16)
    with io.BytesIO() as buf:
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(int_samples.tobytes())
        return buf.getvalue()

class NvidiaNimWhisperEngine(BaseASREngine):
    def __init__(self, model_id: str, device: str = "GPU"):
        self.model_id = model_id
        self.device = device
        self.api_key = os.environ.get("NVIDIA_API_KEY")
        self.uri = os.environ.get("NVIDIA_NIM_URI", DEFAULT_NIM_URI)
        self.function_id = os.environ.get("NVIDIA_NIM_FUNCTION_ID", DEFAULT_NIM_FUNCTION_ID)
        self.cooldown_sec = float(os.environ.get("NVIDIA_NIM_COOLDOWN_SEC", DEFAULT_NIM_COOLDOWN_SEC))
        self.max_chunk_sec = float(os.environ.get("NVIDIA_NIM_MAX_CHUNK_SEC", DEFAULT_NIM_MAX_CHUNK_SEC))
        self._cooldown_until = 0.0
        self._asr_service = None
        self._auth = None
        self._fallback = None

    def _init_nim(self):
        if self._asr_service is not None:
            return
        try:
            import riva.client
        except ImportError as e:
            raise RuntimeError("riva.client is required for NvidiaNimWhisperEngine") from e
        self._auth = riva.client.Auth(
            uri=self.uri,
            use_ssl=True,
            metadata_args=[
                ["function-id", self.function_id],
                ["authorization", f"Bearer {self.api_key}"],
            ],
        )
        self._asr_service = riva.client.ASRService(self._auth)

    def _get_fallback(self):
        if self._fallback is not None:
            return self._fallback
        # Lazy import to avoid circulars
        from modules.inference.engines.faster_whisper_engine import FasterWhisperEngine
        from modules.inference.engines.intel_engine import IntelWhisperEngine
        dev = str(self.device).upper()
        if dev.startswith("GPU") or dev.startswith("NPU"):
            self._fallback = IntelWhisperEngine(self.model_id, device=self.device)
        else:
            self._fallback = FasterWhisperEngine(self.model_id, device="cpu", compute_type="int8")
        return self._fallback

    def transcribe(
        self,
        audio_path: str,
        *,
        language: Optional[str] = None,
        task: str = "transcribe",
        initial_prompt: Optional[str] = None,
        vad_filter: bool = True,
        word_timestamps: bool = False,
        **kwargs
    ) -> Tuple[Iterator[SegmentWrapper], InferenceInfo]:
        if not self.api_key or time.monotonic() < self._cooldown_until:
            return self._get_fallback().transcribe(
                audio_path,
                language=language,
                task=task,
                initial_prompt=initial_prompt,
                vad_filter=vad_filter,
                word_timestamps=word_timestamps,
                **kwargs
            )
        try:
            self._init_nim()
            sr = nemo_chunking.SAMPLE_RATE
            audio = nemo_chunking.decode(audio_path)
            duration = len(audio) / sr
            plan = nemo_chunking.plan(
                audio,
                clip_timestamps=kwargs.get("clip_timestamps"),
                vad_filter=vad_filter,
                vad_parameters=kwargs.get("vad_parameters"),
                max_sec=self.max_chunk_sec,
            )
            segments = []
            detected_lang = language or "en"
            for start, end in plan:
                chunk = audio[int(start * sr):int(end * sr)]
                if chunk.size == 0:
                    continue
                wav_bytes = _encode_wav_bytes(chunk, sample_rate=sr)
                import riva.client
                config = riva.client.RecognitionConfig(
                    language_code=(language or "multi"),
                    max_alternatives=1,
                    enable_automatic_punctuation=True,
                    custom_configuration=("task:translate" if task == "translate" else ""),
                )
                resp = self._asr_service.offline_recognize(wav_bytes, config)
                if not resp or not resp.results:
                    continue
                alt = resp.results[0].alternatives[0]
                text = (alt.transcript or "").strip()
                if not text:
                    continue
                if not language and getattr(alt, "language_code", ""):
                    detected_lang = alt.language_code
                segments.append(SegmentWrapper(start=start, end=end, text=text, words=None))
            info = InferenceInfo(
                language=detected_lang,
                language_probability=1.0,
                duration=duration if duration > 0 else utils.get_audio_duration(audio_path),
                all_language_probs=[(detected_lang, 1.0)],
            )
            return iter(segments), info
        except Exception as e:
            self._cooldown_until = time.monotonic() + self.cooldown_sec
            logger.warning(f"NvidiaNimWhisperEngine: NIM error, falling back for {self.cooldown_sec}s: {e}")
            return self._get_fallback().transcribe(
                audio_path,
                language=language,
                task=task,
                initial_prompt=initial_prompt,
                vad_filter=vad_filter,
                word_timestamps=word_timestamps,
                **kwargs
            )

    def detect_language(self, audio) -> Tuple[str, float, List[Tuple[str, float]]]:
        if not self.api_key or time.monotonic() < self._cooldown_until:
            return self._get_fallback().detect_language(audio)
        try:
            self._init_nim()
            sr = nemo_chunking.SAMPLE_RATE
            samples = nemo_chunking.decode(audio)
            chunk = samples[: int(self.max_chunk_sec * sr)]
            wav_bytes = _encode_wav_bytes(chunk, sample_rate=sr)
            import riva.client
            config = riva.client.RecognitionConfig(
                language_code="multi",
                max_alternatives=1,
                enable_automatic_punctuation=True,
            )
            resp = self._asr_service.offline_recognize(wav_bytes, config)
            lang = None
            if resp and resp.results and resp.results[0].alternatives:
                lang = getattr(resp.results[0].alternatives[0], "language_code", None)
            if not lang:
                return self._get_fallback().detect_language(audio)
            return lang, 1.0, [(lang, 1.0)]
        except Exception as e:
            self._cooldown_until = time.monotonic() + self.cooldown_sec
            logger.warning(f"NvidiaNimWhisperEngine: NIM language detection error, falling back for {self.cooldown_sec}s: {e}")
            return self._get_fallback().detect_language(audio)

    def unload(self):
        self._asr_service = None
        if self._fallback is not None:
            self._fallback.unload()