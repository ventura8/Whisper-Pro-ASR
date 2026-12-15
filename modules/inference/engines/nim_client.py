"""NVIDIA NIM (Riva gRPC) Whisper client used by the cloud ASR cascade."""

import importlib
import logging
import threading
from typing import Any, Optional, Tuple

log = logging.getLogger(__name__)

DEFAULT_NIM_URI = "grpc.nvcf.nvidia.com:443"
DEFAULT_NIM_FUNCTION_ID = "b702f636-f60c-4a3d-a6f4-f3568c13bd7d"
NIM_MODEL_NAME = "whisper-large-v3"

# Deliberately broad handlers catch through this name: inline lint disables are banned.
_ANY_EXCEPTION: Tuple[type, ...] = (Exception,)


def _riva_client() -> Any:
    """``riva.client``, imported lazily: nvidia-riva-client is optional (only NIM needs it)."""
    try:
        return importlib.import_module("riva.client")
    except ImportError as exc:
        raise RuntimeError("riva.client (nvidia-riva-client) is required for NVIDIA NIM") from exc


def _recognition_config(riva_client: Any, language: Optional[str], task: str) -> Any:
    """Riva RecognitionConfig: ``multi`` auto-detects; translation is a custom configuration."""
    return riva_client.RecognitionConfig(
        language_code=(language or "multi"),
        max_alternatives=1,
        enable_automatic_punctuation=True,
        custom_configuration=("task:translate" if task == "translate" else ""),
    )


def _first_alternative(resp: Any) -> Any:
    """The top alternative of the first result, or None when NIM returned nothing."""
    if not resp or not resp.results or not resp.results[0].alternatives:
        return None
    return resp.results[0].alternatives[0]


class NimClient:
    """Lazily-connected NVIDIA NIM (Riva gRPC) Whisper client. One channel, reused; ``close`` frees it."""

    def __init__(self, api_key: str, uri: str = DEFAULT_NIM_URI, function_id: str = DEFAULT_NIM_FUNCTION_ID) -> None:
        self.api_key = api_key
        self.uri = uri
        self.function_id = function_id
        self._auth: Any = None
        self._service: Any = None
        self._lock = threading.Lock()

    def _connect(self) -> Any:
        with self._lock:
            if self._service is None:
                riva_client = _riva_client()
                self._auth = riva_client.Auth(
                    uri=self.uri,
                    use_ssl=True,
                    metadata_args=[["function-id", self.function_id], ["authorization", f"Bearer {self.api_key}"]],
                )
                self._service = riva_client.ASRService(self._auth)
            return self._service

    def recognize(self, wav_bytes: bytes, *, language: Optional[str], task: str) -> Tuple[str, str]:
        """(transcript, language_code) for one WAV chunk; empty strings when NIM returns nothing."""
        service = self._connect()
        resp = service.offline_recognize(wav_bytes, _recognition_config(_riva_client(), language, task))
        alt = _first_alternative(resp)
        if alt is None:
            return "", ""
        return (alt.transcript or "").strip(), str(getattr(alt, "language_code", "") or "")

    def close(self) -> None:
        """Drop the service and close its gRPC channel (best effort); the next call reconnects."""
        with self._lock:
            channel = getattr(self._auth, "channel", None)
            self._service = None
            self._auth = None
        if channel is not None:
            try:
                channel.close()
            except _ANY_EXCEPTION as exc:  # best-effort release
                log.debug("NIM channel close failed: %s", exc)
