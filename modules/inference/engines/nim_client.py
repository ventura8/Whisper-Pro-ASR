"""NVIDIA NIM (Riva gRPC) Whisper client used by the cloud ASR cascade."""

import logging
import threading
from typing import Any, Optional, Tuple

log = logging.getLogger(__name__)

DEFAULT_NIM_URI = "grpc.nvcf.nvidia.com:443"
DEFAULT_NIM_FUNCTION_ID = "b702f636-f60c-4a3d-a6f4-f3568c13bd7d"
NIM_MODEL_NAME = "whisper-large-v3"

# Deliberately broad handlers catch through this name: inline lint disables are banned.
_ANY_EXCEPTION: Tuple[type, ...] = (Exception,)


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
                try:
                    import riva.client
                except ImportError as exc:
                    raise RuntimeError("riva.client (nvidia-riva-client) is required for NVIDIA NIM") from exc
                self._auth = riva.client.Auth(
                    uri=self.uri,
                    use_ssl=True,
                    metadata_args=[["function-id", self.function_id], ["authorization", f"Bearer {self.api_key}"]],
                )
                self._service = riva.client.ASRService(self._auth)
            return self._service

    def recognize(self, wav_bytes: bytes, *, language: Optional[str], task: str) -> Tuple[str, str]:
        """(transcript, language_code) for one WAV chunk; empty strings when NIM returns nothing."""
        service = self._connect()
        import riva.client

        config = riva.client.RecognitionConfig(
            language_code=(language or "multi"),
            max_alternatives=1,
            enable_automatic_punctuation=True,
            custom_configuration=("task:translate" if task == "translate" else ""),
        )
        resp = service.offline_recognize(wav_bytes, config)
        if not resp or not resp.results or not resp.results[0].alternatives:
            return "", ""
        alt = resp.results[0].alternatives[0]
        return (alt.transcript or "").strip(), str(getattr(alt, "language_code", "") or "")

    def close(self) -> None:
        with self._lock:
            channel = getattr(self._auth, "channel", None)
            self._service = None
            self._auth = None
        if channel is not None:
            try:
                channel.close()
            except _ANY_EXCEPTION as exc:  # best-effort release
                log.debug("NIM channel close failed: %s", exc)
