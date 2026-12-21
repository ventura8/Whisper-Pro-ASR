"""One ``task.completed`` analytics event per finished task, built from its archived record.

Every task (ASR and language detection, coalesced or not) passes through the scheduler's
archive step exactly once, so that is where the event is emitted. Only coarse, non-personal
properties are sent: which endpoint class and hardware ran it, how long it took, how fast it
was relative to the audio, and the detected language. Never file names, text, or request data.
"""

import logging
import time
from typing import Any

from modules.core import config
from modules.monitoring import error_reporting

logger = logging.getLogger(__name__)

# Route path -> stable label. Anything else (including paths with IDs) is reported as "other".
_ENDPOINTS = {
    "/asr": "asr",
    "/v1/audio/transcriptions": "openai_transcriptions",
    "/v1/audio/translations": "openai_translations",
    "/detect-language": "detect_language",
    "/detectlang": "detect_language",
}


def _measurement(value: Any) -> float | None:
    """Distinguish a measured zero from a missing or invalid duration."""
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if 0.0 <= number < float("inf") else None


def _number(value: Any) -> float:
    """A finite non-negative float, or 0.0 for anything else."""
    return _measurement(value) or 0.0


def _result(task: dict[str, Any]) -> dict[str, Any]:
    result = task.get("result")
    return result if isinstance(result, dict) else {}


def _since(start: float) -> float:
    """Seconds since ``start``; 0.0 when the task has no valid start time."""
    return max(0.0, time.time() - start) if start > 0 else 0.0


def _optional_timings(perf: dict[str, Any], elapsed: float, audio: float) -> dict[str, float]:
    """Report only available stages and derive wall-clock speed before rounding durations."""
    timings = {}
    for key in ("isolation_sec", "montage_sec"):
        value = _measurement(perf.get(key))
        if value is not None:
            timings[key] = round(value, 2)
    if elapsed and audio:
        timings["end_to_end_real_time_factor"] = round(elapsed / audio, 3)
    return timings


def _timings(task: dict[str, Any], result: dict[str, Any]) -> dict[str, float]:
    perf = result.get("performance") if isinstance(result.get("performance"), dict) else {}
    audio = _number(task.get("video_duration")) or _number(result.get("video_duration_sec"))
    inference = _number(perf.get("inference_sec"))
    elapsed = _since(_number(task.get("start_time")))
    return {
        "audio_sec": round(audio, 1),
        "total_sec": round(elapsed, 1),
        **_optional_timings(perf, elapsed, audio),
        "queue_sec": round(_number(perf.get("queue_sec")), 1),
        "inference_sec": round(inference, 1),
        # Inference time per second of audio: below 1.0 is faster than real time.
        "real_time_factor": round(inference / audio, 3) if audio else 0.0,
    }


def _first(record: dict[str, Any], *keys: str, default: str = "none") -> str:
    """The first non-empty value among ``keys``, as text."""
    for key in keys:
        if record.get(key):
            return str(record[key])
    return default


def _probability(result: dict[str, Any]) -> Any:
    """ASR results carry ``language_probability``; language detection reports ``confidence``."""
    return result["language_probability"] if "language_probability" in result else result.get("confidence")


def _segment_count(result: dict[str, Any]) -> int:
    segments = result.get("segments")
    return len(segments) if isinstance(segments, list) else 0


def summary(task: dict[str, Any]) -> dict[str, Any]:
    """Event properties for one archived task."""
    result = _result(task)
    return {
        "task_type": _first(task, "type", default="ASR/LD"),
        "endpoint": _ENDPOINTS.get(_first(task, "endpoint", default=""), "other"),
        "priority": bool(task.get("is_priority")),
        "unit_type": _first(task, "history_unit_type", "unit_type"),
        "unit_name": _first(task, "history_unit_name", "unit_name"),
        "language": _first(result, "language", "detected_language")[:16],
        "language_probability": round(_number(_probability(result)), 2),
        "segments": _segment_count(result),
        **_timings(task, result),
    }


def report_finished(task: dict[str, Any]) -> None:
    """Emit ``task.completed`` for a successfully archived task; failures are reported where they happen."""
    if task.get("status") != "completed" or not error_reporting.is_enabled():
        return
    error_reporting.capture_event("task.completed", **summary(task))


def report_preempted(unit_id: str) -> None:
    """A running task was paused so a priority (language-detection) task could use its unit."""
    logger.debug("[Engine] Task marked as paused (status=queued, stage=Paused for Priority Task)")
    error_reporting.capture_event("task.preempted", unit_type=_unit_type(unit_id))


def _unit_type(unit_id: str) -> str:
    """The configured unit type (same label task.completed uses), looked up by unit id."""
    for unit in getattr(config, "HARDWARE_UNITS", []):
        if isinstance(unit, dict) and unit.get("id") == unit_id:
            return _first(unit, "type")
    return "none"


def _unit_label(unit: dict[str, Any]) -> str:
    return _first(unit, "name", "type", default="?")


def _joined(values: set[str], separator: str) -> str:
    return separator.join(sorted(values)) or "none"


def hardware_context(units: list[dict[str, Any]]) -> dict[str, Any]:
    """Startup tags describing the machine: which accelerators the scheduler is using."""
    valid = [unit for unit in units if isinstance(unit, dict)]
    return {
        "hardware_units": _joined({_unit_label(unit) for unit in valid}, ", "),
        "unit_types": _joined({_first(unit, "type", default="?") for unit in valid}, ","),
        "unit_count": len(units),
    }
