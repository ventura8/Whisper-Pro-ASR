"""NVIDIA NIM (Riva gRPC) whisper-large-v3 engine with a local-hardware fallback.

A single-provider :class:`CloudWhisperEngine`: the gRPC client, chunking, cooldown, local
fallback and resource cleanup all live there, so this module only maps the NIM-specific
environment knobs (``NVIDIA_NIM_COOLDOWN_SEC``, ``NVIDIA_NIM_MAX_CHUNK_SEC``) onto it.
"""

from modules.inference.engines.cloud_whisper_engine import (  # noqa: F401 -- re-exported for callers
    DEFAULT_NIM_FUNCTION_ID,
    DEFAULT_NIM_URI,
    PROVIDER_NIM,
    CloudWhisperEngine,
    _encode_wav_bytes,
    _env_float,
)

DEFAULT_NIM_COOLDOWN_SEC = 60.0
DEFAULT_NIM_MAX_CHUNK_SEC = 28.0


class NvidiaNimWhisperEngine(CloudWhisperEngine):
    """NVIDIA NIM only; falls back to the unit's local engine when NIM is unconfigured or benched."""

    def __init__(self, model_id: str, device: str = "GPU") -> None:
        super().__init__(model_id, device=device, provider=PROVIDER_NIM)
        self.cooldown_sec = _env_float("NVIDIA_NIM_COOLDOWN_SEC", DEFAULT_NIM_COOLDOWN_SEC)
        self.max_chunk_sec = _env_float("NVIDIA_NIM_MAX_CHUNK_SEC", DEFAULT_NIM_MAX_CHUNK_SEC, minimum=1.0)

    @property
    def api_key(self) -> str:
        return self.nvidia_api_key
