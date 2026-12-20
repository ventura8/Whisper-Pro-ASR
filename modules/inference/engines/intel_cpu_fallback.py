"""Move an Intel Whisper pipeline to the CPU when the requested accelerator cannot run it.

Kept out of ``intel_engine`` so that module stays inside the 600-line limit. The NPU
path already used this fallback; the GPU path needs the same recovery when OpenVINO
reports that the GPU context was never initialized (missing ``/dev/dri``, a driver
reset, or a container started without the render node).
"""

from __future__ import annotations

import logging
from typing import Any, Callable

logger = logging.getLogger(__name__)


def fallback_to_cpu(engine: Any, model_path: str, load_pipeline: Callable[[str, str], None], reason: str) -> bool:
    """Load ``model_path`` on CPU, rewrite ``engine.device``, and say so loudly.

    Returns False when the CPU pipeline cannot be loaded either, so the caller can
    re-raise the original accelerator failure.
    """
    try:
        load_pipeline(model_path, "CPU")
    except (RuntimeError, ValueError, ImportError, OSError) as exc:
        logger.exception("[Intel] Fallback to CPU also failed: %s", exc)
        return False
    engine.device = "CPU"
    logger.error("[Intel] ASR FALLING BACK to the CPU; %s", reason)
    return True
