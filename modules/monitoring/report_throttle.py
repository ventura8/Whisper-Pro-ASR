"""Stop one broken installation from repeating the same report all day.

A failure that recurs on every request says nothing new after the first few: a single
installation whose model could not be downloaded sent 1,071 of the 1,092 errors received over
v1.6.3 and v1.6.4, within half an hour. Each distinct failure is reported up to
:data:`LIMIT` times an hour. The first report of the next hour carries how many were held
back, so the real volume stays visible. The local log is not affected.
"""

from __future__ import annotations

import re
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Optional

LIMIT = 5
WINDOW_SEC = 3600.0
#: Distinct failures remembered; the oldest is forgotten first.
_MAX_KEYS = 256
#: Error ids, offsets, byte counts and process ids differ between repeats of one failure. Units go too.
_VARIABLE = re.compile(r"\b[0-9a-f]*\d[\w.]*", re.IGNORECASE)

#: Tags that tell one failure from another; the rest describe the machine it happened on.
_CAUSE_TAGS = ("event", "fallback_stage", "context", "error", "reason", "cause", "family")

BeforeSend = Callable[[dict[str, Any], Any], Optional[dict[str, Any]]]


@dataclass
class _Window:
    """One failure's current hour."""

    started: float
    seen: int = 0

    @property
    def held_back(self) -> int:
        """How many of its repeats were not reported."""
        return max(0, self.seen - LIMIT)


class Throttle:
    """Wraps a ``before_send`` hook."""

    def __init__(self, before_send: BeforeSend) -> None:
        self._before_send = before_send
        self._windows: dict[tuple, _Window] = {}
        self._lock = threading.Lock()

    def send(self, event: dict[str, Any], hint: Any) -> Optional[dict[str, Any]]:
        """The wrapped hook's answer, or None to drop a repeat."""
        cleaned = self._before_send(event, hint)  # first: temporary paths differ between repeats until it removes them
        return None if cleaned is None else self._admitted(cleaned)

    def _admitted(self, event: dict[str, Any]) -> Optional[dict[str, Any]]:
        allowed, held_back = self.admit(_identity(event))
        if not allowed:
            return None
        if held_back:
            event["tags"] = {**(event.get("tags") or {}), "repeats_held_back": str(held_back)}
        return _grouped_by_cause(event)

    def admit(self, key: tuple) -> tuple[bool, int]:
        """Whether to report this one, and how many the previous window held back."""
        now = time.monotonic()
        held_back = 0
        with self._lock:
            window = self._windows.get(key)
            if window is None or now - window.started >= WINDOW_SEC:
                held_back = window.held_back if window else 0
                window = self._open(key, now)
            window.seen += 1
            return window.seen <= LIMIT, held_back

    def _open(self, key: tuple, now: float) -> _Window:
        self._windows.pop(key, None)
        while len(self._windows) >= _MAX_KEYS:
            del self._windows[next(iter(self._windows))]
        self._windows[key] = _Window(now)
        return self._windows[key]


def _identity(event: dict[str, Any]) -> tuple:
    """What makes two reports the same failure."""
    tags = event.get("tags") or {}
    parts = [event.get("level"), event.get("transaction"), _text(event), *_exceptions(event), *_stacks(event)]
    parts.extend(tags.get(name) for name in (*_CAUSE_TAGS, "unit"))
    return tuple(_VARIABLE.sub("#", str(part)) for part in parts)


def _grouped_by_cause(event: dict[str, Any]) -> dict[str, Any]:
    """Give a report without an exception a grouping key of its own.

    Better Stack groups those by their text and ignores only long numbers. One resume bug became
    five issues, as each ffmpeg command had another timestamp, while 155 failed tasks with four
    different causes were one issue named "task.failed". Exceptions group by type and stack.
    """
    if not _exceptions(event):
        event["fingerprint"] = [_VARIABLE.sub("#", str(part)) for part in (_text(event), *_causes(event))]
    return event


def _causes(event: dict[str, Any]) -> list[str]:
    tags = event.get("tags") or {}
    return [f"{name}={tags[name]}" for name in _CAUSE_TAGS if tags.get(name)]


def _text(event: dict[str, Any]) -> Any:
    logentry = event.get("logentry") or {}
    return logentry.get("formatted") or logentry.get("message") or event.get("message")


def _exceptions(event: dict[str, Any]) -> list[str]:
    values = (event.get("exception") or {}).get("values") or []
    return [f"{item.get('type')}: {item.get('value')}" for item in values]


def _stacks(event: dict[str, Any]) -> list[str]:
    """The functions each exception came through: one text can have several origins."""
    values = (event.get("exception") or {}).get("values") or []
    return [" ".join(str(frame.get("function")) for frame in _frames(item)) for item in values]


def _frames(exception: dict[str, Any]) -> list[dict[str, Any]]:
    return (exception.get("stacktrace") or {}).get("frames") or []
