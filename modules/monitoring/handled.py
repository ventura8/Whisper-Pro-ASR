"""Coarse, rate-limited diagnostics for failures hidden by successful fallbacks."""

import re
import threading
import time
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from typing import Any

from modules.monitoring import error_reporting

_LOCK = threading.Lock()
_PENDING: dict[str, tuple[str, int]] = {}
_WORKER = threading.Event()
_LAST: dict[tuple[str, str], float] = {}
_STAGES = frozenset(
    {
        "uvr.disk_full",
        "uvr.onnx_setup",
        "uvr.load",
        "uvr.cpu_retry",
        "uvr.original_audio",
        "uvr.worker_retry",
        "vad.analysis",
        "gap.language",
        "gap.scan",
        "gap.extract",
        "gap.decode",
        "diarization.fallback",
        "engine.unload",
        "engine.worker_retry",
        "engine.cpu_retry",
        "uvr.device_retry",
        "uvr.unload",
        "engine.shutdown",
        "uvr.shutdown",
        "upload.async_write",
        "upload.sync_write",
        "storage.cleanup",
        "storage.read",
        "storage.history_import",
        "storage.analytics_read",
    }
)


@contextmanager
def worker_scope() -> Iterator[None]:
    """The separation thread shares the request loop's buffer. Never initialize an SDK in a child."""
    _WORKER.set()
    try:
        yield
    finally:
        _WORKER.clear()
        take_pending()


def take_pending() -> dict[str, tuple[str, int]]:
    """Transfer at most one diagnostic per known stage to the next existing RPC response."""
    with _LOCK:
        batch = _PENDING.copy()
        _PENDING.clear()
        return batch


def record(stage: str, error: Exception, facts: Mapping[str, str] | None = None) -> None:
    """Never serialize exception text, traceback objects, user paths or locals.

    ``facts`` become tags. The caller vouches that they are fixed words or numbers. Those recorded
    inside a worker are dropped: its replies carry only the stage, the class and the line.
    """
    if stage not in _STAGES:
        return
    line = error.__traceback__.tb_lineno if error.__traceback__ else 0
    name = type(error).__name__
    detail = (name if re.fullmatch(r"[A-Za-z_]\w{0,63}", name, re.ASCII) else "Exception", line)
    if _WORKER.is_set():
        with _LOCK:
            _PENDING[stage] = detail
    else:
        deliver({stage: detail}, facts)


def _permit(stage: str, kind: str) -> bool:
    now = time.monotonic()
    key = (stage, kind)
    with _LOCK:
        if now - _LAST.get(key, -300.0) < 300:
            return False
        if len(_LAST) >= 128:
            _LAST.pop(next(iter(_LAST)))
        _LAST[key] = now
    return True


def deliver(batch: dict[str, tuple[str, int]], facts: Mapping[str, str] | None = None) -> None:
    """Deliver outside the worker channel lock, respecting the parent's live opt-out."""
    if not error_reporting.is_enabled():
        return
    for stage, (kind, line) in batch.items():
        if stage in _STAGES and _permit(stage, kind):
            _capture(stage, kind, line, facts)


def _capture(stage: str, kind: str, line: int, facts: Mapping[str, str] | None) -> None:
    value: dict[str, Any] = {"type": kind, "value": stage, "mechanism": {"type": "fallback", "handled": True}}
    error_reporting.capture_handled(
        {
            "level": "warning",
            "exception": {"values": [value]},
            "fingerprint": ["handled", stage, kind],
            "tags": {**(facts or {}), "fallback_stage": stage, "catch_line": str(line)},
        }
    )
