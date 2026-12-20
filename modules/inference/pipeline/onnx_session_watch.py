"""Count the ONNX sessions the patched InferenceSession builds, to catch ones it never saw.

A session built from an onnxruntime the patch did not reach gets no device options, so an
OpenVINO EP in it runs on the CPU and neither the device report nor the fallback warning
fires. The UVR worker on an Arc A380 hit exactly that after bootstrap re-imported
onnxruntime; a load that adds no session to this count is warned about instead.
"""

import logging
import threading

logger = logging.getLogger(__name__)

#: Per thread: a model builds its session on the thread that loads it, so another
#: preprocessor's session built meanwhile can't make this load look seen.
_SEEN = threading.local()


def note_session_seen() -> None:
    """Count a session built through the patched InferenceSession on this thread."""
    _SEEN.count = sessions_seen() + 1


def sessions_seen() -> int:
    """How many sessions the patched InferenceSession has built on this thread."""
    return getattr(_SEEN, "count", 0)


def warn_if_session_unseen(model_instance, seen_before: int) -> bool:
    """Warn when a model loaded an ONNX Runtime session the patch never saw. True when warned."""
    if model_instance is None or getattr(model_instance, "uses_pytorch_inference", True) is not False:
        return False
    if sessions_seen() > seen_before:
        return False
    logger.warning(
        "[System] %s built its ONNX session outside the patched InferenceSession; "
        "the requested device was not passed and its device cannot be reported",
        type(model_instance).__name__,
    )
    return True
