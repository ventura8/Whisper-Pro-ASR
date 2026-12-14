"""Cloud-first priority language detection for the cloud ASR engines (CLOUD-WHISPER & co.).

A priority ``/detect-language`` request used to follow the local-hardware recipe whatever
the engine: ``wait_for_priority`` paused the standard task on a unit (with one unit, a
*cloud* transcription that was not using the card at all), the montage was vocal-isolated
by UVR on that unit's GPU, and only then did the cloud engine see the audio. With a cloud
engine none of that local work is needed while a provider in ``CLOUD_WHISPER_ORDER`` is
ready: the montage is plain CPU FFmpeg, and the providers detect on raw audio.

This module resolves the cloud engine that serves detection and wraps it so detection can
run *without holding a scheduler unit* and without ever touching local hardware. Any
cloud unavailability escapes as ``CloudProvidersUnavailable``; the caller then requests
the deferred preemption and runs the normal unit-scoped path (UVR + local fallback) --
local hardware stays the last resort of the cascade, never the first step.
"""

import importlib
import logging
import threading
from typing import Any, Optional

from modules.core import config, engine_registry
from modules.inference.engines import cloud_request_policy

logger = logging.getLogger(__name__)

_CLOUD_ENGINE_MODULE = "modules.inference.engines.cloud_whisper_engine"

#: One detection engine per cloud engine type, created lazily. Separate from MODEL_POOL on
#: purpose: a pooled engine may live behind an isolated worker (no cloud-only RPC), and its
#: ``active_provider`` attributes the *transcription* on that unit for the dashboard.
#: Provider cooldowns are NOT per engine: every CloudWhisperEngine reads and writes the shared
#: cloud_provider_state registry, so a provider benched here is benched for the pool too.
_ENGINES: dict[str, Any] = {}

#: Activity key detection calls are recorded under (cloud_telemetry.DETECTION_ACTIVITY_KEY).
DETECTION_ACTIVITY_KEY = "cloud-detection"
_ENGINES_LOCK = threading.Lock()


def _cloud_engine_type() -> Optional[str]:
    """The cloud engine the deployment runs on its first unit, or None for a local engine."""
    units = list(getattr(config, "HARDWARE_UNITS", None) or [])
    if not units:
        return None
    engine_type = str(config.engine_for_unit(units[0]) or "").strip().upper()
    return engine_type if engine_registry.is_cloud_engine(engine_type) else None


def _get_engine(engine_type: str) -> Any:
    with _ENGINES_LOCK:
        engine = _ENGINES.get(engine_type)
        if engine is None:
            module = importlib.import_module(_CLOUD_ENGINE_MODULE)
            engine = module.CloudWhisperEngine(
                config.model_id_for_engine(engine_type),
                device=config.HARDWARE_UNITS[0]["id"],
                provider=engine_registry.CLOUD_ENGINE_PROVIDERS[engine_type],
            )
            # Not the unit id: detection holds no unit and must not show as its transcription.
            engine.activity_key = DETECTION_ACTIVITY_KEY
            _ENGINES[engine_type] = engine
        return engine


def cloud_detection_engine() -> Optional[Any]:
    """The cloud engine to detect with, or None when detection must use local hardware.

    None when the deployment runs a local engine, when PRIVACY_MODE or the request's
    ``local_only`` forbids external providers, or when no provider of the cascade is
    configured and out of cooldown right now.
    """
    if cloud_request_policy.is_local_only():
        return None
    engine_type = _cloud_engine_type()
    if engine_type is None:
        return None
    engine = _get_engine(engine_type)
    return engine if engine.has_ready_provider("transcribe") else None


def unavailable_error() -> type:
    """The exception class signalling that the cloud cascade is exhausted."""
    return importlib.import_module(_CLOUD_ENGINE_MODULE).CloudProvidersUnavailable


class CloudOnlyDetector:
    """Engine facade for the detection pipeline that can never reach local hardware.

    ``detect_language`` answers from the cloud cascade only. ``transcribe`` -- which the
    pipeline uses as its detection fallback -- raises instead of decoding, because the
    cloud engine's transcribe would load the local fallback engine on a unit this task
    does not hold.
    """

    def __init__(self, engine: Any) -> None:
        self.engine = engine

    def detect_language(self, audio: Any):
        """Cloud-only detection; raises CloudProvidersUnavailable when every provider fails."""
        return self.engine.detect_language_cloud_only(audio)

    def transcribe(self, *_args: Any, **_kwargs: Any):
        """Never served here: signal the caller to schedule the local path instead."""
        raise unavailable_error()("Cloud-only detection has no transcription fallback.")


def reset_engines() -> None:
    """Drop the cached detection engines (tests and model reloads)."""
    with _ENGINES_LOCK:
        engines = list(_ENGINES.values())
        _ENGINES.clear()
    for engine in engines:
        try:
            engine.unload()
        except (RuntimeError, OSError, AttributeError) as exc:
            logger.debug("[LD] Cloud detection engine unload failed: %s", exc)
