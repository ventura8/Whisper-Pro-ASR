"""Provider ids, credentials and models for the cloud Whisper cascade, read from the environment.

Kept apart from :mod:`cloud_whisper_engine` so the engine holds one settings object instead of
a dozen credential attributes, and so readiness rules ("which env vars does a provider need")
live in one table rather than an if-chain.
"""

import logging
import os
from dataclasses import dataclass
from typing import Dict, Tuple

from modules.inference.engines.nim_client import DEFAULT_NIM_FUNCTION_ID, DEFAULT_NIM_URI, NIM_MODEL_NAME

log = logging.getLogger(__name__)

PROVIDER_GROQ = "groq"
PROVIDER_NIM = "nvidia-nim"
PROVIDER_GROQ_TURBO = "groq-turbo"
PROVIDER_CLOUDFLARE = "cloudflare"
PROVIDER_HF = "hf-inference"

SUPPORTED_PROVIDERS = (PROVIDER_GROQ, PROVIDER_NIM, PROVIDER_GROQ_TURBO, PROVIDER_CLOUDFLARE, PROVIDER_HF)
GROQ_PROVIDERS = (PROVIDER_GROQ, PROVIDER_GROQ_TURBO)

#: Groq accepts large files (25 MB on the free tier); 600 s of 16 kHz 16-bit mono is ~19 MB.
GROQ_MAX_CHUNK_SEC = 600.0

#: Settings fields that must all be non-empty for a provider to count as configured.
_REQUIRED_CREDENTIALS: Dict[str, Tuple[str, ...]] = {
    PROVIDER_GROQ: ("groq_api_key",),
    PROVIDER_GROQ_TURBO: ("groq_api_key",),
    PROVIDER_NIM: ("nvidia_api_key",),
    PROVIDER_CLOUDFLARE: ("cloudflare_api_key", "cloudflare_account_id"),
    PROVIDER_HF: ("hf_token",),
}


def env_float(name: str, default: float, minimum: float = 0.0) -> float:
    """``float(env[name])`` clamped to ``minimum``; a malformed value logs and uses ``default``."""
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return max(minimum, float(raw))
    except ValueError:
        log.warning("Invalid %s=%r; using %.1f.", name, raw, default)
        return default


@dataclass
class CloudProviderSettings:
    """Credentials, endpoints and model names for every supported cloud provider."""

    groq_api_key: str = ""
    groq_model: str = "whisper-large-v3"
    groq_turbo_model: str = "whisper-large-v3-turbo"
    groq_max_chunk_sec: float = GROQ_MAX_CHUNK_SEC
    nvidia_api_key: str = ""
    nim_uri: str = DEFAULT_NIM_URI
    nim_function_id: str = DEFAULT_NIM_FUNCTION_ID
    cloudflare_api_key: str = ""
    cloudflare_account_id: str = ""
    cloudflare_model: str = "@cf/openai/whisper-large-v3-turbo"
    hf_token: str = ""
    hf_model: str = "openai/whisper-large-v3"

    @classmethod
    def from_env(cls) -> "CloudProviderSettings":
        """Read every provider's settings from the environment (no network, no validation)."""
        return cls(
            groq_api_key=os.getenv("GROQ_API_KEY", ""),
            groq_model=os.getenv("GROQ_WHISPER_MODEL", "whisper-large-v3"),
            groq_turbo_model=os.getenv("GROQ_TURBO_WHISPER_MODEL", "whisper-large-v3-turbo"),
            groq_max_chunk_sec=env_float("GROQ_MAX_CHUNK_SEC", GROQ_MAX_CHUNK_SEC, minimum=1.0),
            nvidia_api_key=os.getenv("NVIDIA_API_KEY", ""),
            nim_uri=os.getenv("NVIDIA_NIM_URI", DEFAULT_NIM_URI),
            nim_function_id=os.getenv("NVIDIA_NIM_FUNCTION_ID", DEFAULT_NIM_FUNCTION_ID),
            cloudflare_api_key=os.getenv("CLOUDFLARE_API_KEY", ""),
            cloudflare_account_id=os.getenv("CLOUDFLARE_ACCOUNT_ID", ""),
            cloudflare_model=os.getenv("CLOUDFLARE_WHISPER_MODEL", "@cf/openai/whisper-large-v3-turbo"),
            hf_token=os.getenv("HF_TOKEN", ""),
            hf_model=os.getenv("HF_WHISPER_MODEL", "openai/whisper-large-v3"),
        )

    def is_configured(self, provider: str) -> bool:
        """Whether every credential ``provider`` needs is set (unknown providers never are)."""
        fields = _REQUIRED_CREDENTIALS.get(provider)
        return bool(fields) and all(getattr(self, name) for name in fields)

    def provider_model(self, provider: str) -> str:
        """The model ``provider`` is asked to run ("" for an unknown provider)."""
        return {
            PROVIDER_GROQ: self.groq_model,
            PROVIDER_GROQ_TURBO: self.groq_turbo_model,
            PROVIDER_NIM: NIM_MODEL_NAME,
            PROVIDER_CLOUDFLARE: self.cloudflare_model,
            PROVIDER_HF: self.hf_model,
        }.get(provider, "")
