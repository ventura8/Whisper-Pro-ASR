"""Process-wide, thread-safe registry of cloud ASR provider state.

Every holder of a :class:`CloudWhisperEngine` -- the pooled per-unit engines, the cloud-only
priority detector (``cloud_detection``) and the dashboard's env-derived probe engines --
reads and writes provider cooldowns *here*, so a provider that returned 429 to one of them is
benched for all of them. Before this registry each instance kept its own ``_cooldowns`` dict:
a pooled engine would keep hammering a provider the detector had just benched, bursting more
429s, and the dashboard showed "ready" for a provider that was cooling down elsewhere.

It also records what is running right now, per hardware unit: which provider is serving a
request (a refcount, so concurrent requests on one unit never clobber each other's
attribution) and whether a request fell back to the unit's local engine.

Cross-process sharing (``ASR_ISOLATE_ENGINES=true``): the pooled engine then lives in a worker
process whose memory the dashboard cannot see, and the worker's RPC channel is held for the
whole length of a transcription stream, so it cannot be asked either. Instead, once the parent
enables sharing (``enable_sharing``, called by IsolatedEngine before spawning a worker), each
process publishes a small JSON snapshot to a directory private to that parent, and readers
merge every peer's snapshot with their own. Cooldown deadlines are wall-clock (``time.time``)
so they compare across processes. Sharing is off unless enabled, so single-process
deployments and the test suite never touch the filesystem.
"""

import contextlib
import json
import logging
import os
import tempfile
import threading
import time
from collections import Counter
from typing import Any, Iterator, Optional

log = logging.getLogger(__name__)

#: Environment variable naming the shared snapshot directory; inherited by worker processes.
STATE_DIR_ENV = "WHISPER_CLOUD_STATE_DIR"
#: Cap on cloud language detections in flight at once (process-wide). Montage voting fires one
#: request per sampled segment; several priority requests together used to burst a provider's
#: rate limit and bench it for everyone.
MAX_CONCURRENT_DETECTIONS_ENV = "CLOUD_DETECT_MAX_CONCURRENCY"
DEFAULT_MAX_CONCURRENT_DETECTIONS = 2

_LOCK = threading.RLock()
#: provider -> wall-clock deadline (``time.time``) until which it is benched.
_COOLDOWNS: dict[str, float] = {}
#: unit key -> Counter(provider -> requests in flight).
_ACTIVE: dict[str, Counter] = {}
#: unit key -> requests currently served by the local fallback engine.
_FALLBACK: Counter = Counter()
#: unit keys whose local fallback engine is loaded (holding device memory).
_FALLBACK_LOADED: set[str] = set()

_DETECTION_SLOTS: dict[str, Any] = {"semaphore": None, "limit": 0}


def _max_concurrent_detections() -> int:
    raw = os.getenv(MAX_CONCURRENT_DETECTIONS_ENV, "")
    try:
        return max(1, int(raw)) if raw.strip() else DEFAULT_MAX_CONCURRENT_DETECTIONS
    except ValueError:
        log.warning("Invalid %s=%r; using %d.", MAX_CONCURRENT_DETECTIONS_ENV, raw, DEFAULT_MAX_CONCURRENT_DETECTIONS)
        return DEFAULT_MAX_CONCURRENT_DETECTIONS


def _detection_semaphore() -> threading.BoundedSemaphore:
    with _LOCK:
        limit = _max_concurrent_detections()
        if _DETECTION_SLOTS["semaphore"] is None or _DETECTION_SLOTS["limit"] != limit:
            _DETECTION_SLOTS["semaphore"] = threading.BoundedSemaphore(limit)
            _DETECTION_SLOTS["limit"] = limit
        return _DETECTION_SLOTS["semaphore"]


@contextlib.contextmanager
def detection_slot() -> Iterator[None]:
    """Hold one of the bounded cloud-detection slots for the duration of one provider call.

    Blocks until a slot frees up. Bounded progress: every holder releases in ``finally``
    after a single HTTP/gRPC call that itself has a finite timeout, so waiters always advance.
    """
    semaphore = _detection_semaphore()
    semaphore.acquire()
    try:
        yield
    finally:
        semaphore.release()


# ---------------------------------------------------------------------- cooldowns
def set_cooldown(provider: str, delay_sec: float) -> float:
    """Bench ``provider`` for ``delay_sec``; never shortens an existing, longer cooldown."""
    deadline = time.time() + max(0.0, float(delay_sec))
    with _LOCK:
        _COOLDOWNS[provider] = max(deadline, _COOLDOWNS.get(provider, 0.0))
        deadline = _COOLDOWNS[provider]
    _publish()
    return deadline


def cooldown_deadline(provider: str) -> float:
    """Wall-clock deadline of ``provider``'s cooldown across this process and its peers (0 = none)."""
    with _LOCK:
        local = _COOLDOWNS.get(provider, 0.0)
    peer = max((float(snap.get("cooldowns", {}).get(provider, 0.0)) for snap in _peer_snapshots()), default=0.0)
    return max(local, peer)


def cooldown_remaining(provider: str) -> float:
    """Seconds until ``provider`` is usable again (0.0 when ready)."""
    return max(0.0, cooldown_deadline(provider) - time.time())


def is_cooling(provider: str) -> bool:
    """Whether ``provider`` is benched here or by a peer worker."""
    return cooldown_remaining(provider) > 0.0


def clear_cooldown(provider: Optional[str] = None) -> None:
    """Lift one provider's cooldown in this process, or every one when ``provider`` is None."""
    with _LOCK:
        if provider is None:
            _COOLDOWNS.clear()
        else:
            _COOLDOWNS.pop(provider, None)
    _publish()


# ---------------------------------------------------------------------- live activity
def _unit_key(unit: Any) -> str:
    return str(unit or "")


@contextlib.contextmanager
def serving(unit: Any, provider: str) -> Iterator[None]:
    """Mark ``provider`` as serving one request on ``unit`` (refcounted, nest/overlap safe)."""
    key = _unit_key(unit)
    with _LOCK:
        _ACTIVE.setdefault(key, Counter())[provider] += 1
    _publish()
    try:
        yield
    finally:
        with _LOCK:
            counts = _ACTIVE.get(key)
            if counts is not None:
                counts[provider] -= 1
                if counts[provider] <= 0:
                    del counts[provider]
                if not counts:
                    _ACTIVE.pop(key, None)
        _publish()


@contextlib.contextmanager
def local_fallback(unit: Any) -> Iterator[None]:
    """Mark one request on ``unit`` as served by the local fallback engine (refcounted)."""
    key = _unit_key(unit)
    with _LOCK:
        _FALLBACK[key] += 1
    _publish()
    try:
        yield
    finally:
        with _LOCK:
            _FALLBACK[key] -= 1
            if _FALLBACK[key] <= 0:
                del _FALLBACK[key]
        _publish()


def set_fallback_loaded(unit: Any, loaded: bool) -> None:
    """Record whether ``unit``'s local fallback engine is loaded (for the dashboard)."""
    with _LOCK:
        if loaded:
            _FALLBACK_LOADED.add(_unit_key(unit))
        else:
            _FALLBACK_LOADED.discard(_unit_key(unit))
    _publish()


def fallback_loaded(unit: Any) -> bool:
    """Whether ``unit``'s local fallback engine is loaded in this process or a peer."""
    key = _unit_key(unit)
    return any(key in (snap.get("fallback_loaded") or []) for snap in _all_snapshots())


def _all_snapshots() -> list[dict[str, Any]]:
    return [_local_snapshot()] + _peer_snapshots()


def _entries_for(field: str, unit: Any) -> list[Any]:
    """Every snapshot's ``field`` value for ``unit`` (every unit when None)."""
    wanted = None if unit is None else _unit_key(unit)
    values = []
    for snap in _all_snapshots():
        values.extend(_field_values(snap, field, wanted))
    return values


def _field_values(snap: dict[str, Any], field: str, wanted: Optional[str]) -> list[Any]:
    entries = snap.get(field) or {}
    if wanted is None:
        return list(entries.values())
    return [entries[wanted]] if wanted in entries else []


def active_providers(unit: Any = None) -> list[str]:
    """Providers serving requests right now -- on ``unit``, or on any unit when None.

    Ordered by in-flight count (most first), so a single attribution picks the busiest.
    """
    totals: Counter = Counter()
    for counts in _entries_for("active", unit):
        totals.update({p: int(n) for p, n in counts.items() if int(n) > 0})
    return [p for p, _ in totals.most_common()]


def fallback_active(unit: Any = None) -> bool:
    """Whether any request on ``unit`` (any unit when None) is running on local fallback."""
    return any(int(count) > 0 for count in _entries_for("fallback", unit))


# ---------------------------------------------------------------------- cross-process sharing
def enable_sharing() -> str:
    """Turn on cross-process sharing (parent side) and return the snapshot directory.

    The directory is private to this parent process (its pid is in the name) so a previous
    run's snapshots are never mistaken for live state. Exported through the environment so
    every worker spawned afterwards publishes into the same place.
    """
    path = os.environ.get(STATE_DIR_ENV)
    if not path:
        path = os.path.join(tempfile.gettempdir(), f"whisper-pro-asr-cloud-state-{os.getpid()}")
        os.environ[STATE_DIR_ENV] = path
    os.makedirs(path, exist_ok=True)
    _publish()
    return path


def _state_dir() -> Optional[str]:
    return os.environ.get(STATE_DIR_ENV) or None


def _local_snapshot() -> dict[str, Any]:
    with _LOCK:
        return {
            "pid": os.getpid(),
            "cooldowns": dict(_COOLDOWNS),
            "active": {k: dict(v) for k, v in _ACTIVE.items()},
            "fallback": dict(_FALLBACK),
            "fallback_loaded": sorted(_FALLBACK_LOADED),
        }


def _publish() -> None:
    """Atomically write this process's snapshot when sharing is enabled; best effort."""
    path = _state_dir()
    if not path:
        return
    target = os.path.join(path, f"{os.getpid()}.json")
    tmp = f"{target}.{threading.get_ident()}.tmp"
    try:
        os.makedirs(path, exist_ok=True)
        with open(tmp, "w", encoding="utf-8") as handle:
            json.dump(_local_snapshot(), handle)
        os.replace(tmp, target)
    except OSError as exc:
        log.debug("Cloud provider state publish failed: %s", exc)
        with contextlib.suppress(OSError):
            os.remove(tmp)


def _pid_alive(pid: int) -> bool:
    """Liveness via /proc where available (Linux containers); assume alive elsewhere."""
    if not os.path.isdir("/proc"):
        return True
    return os.path.exists(f"/proc/{pid}")


def _read_snapshot(path: str) -> Optional[dict[str, Any]]:
    try:
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _peer_files(path: str) -> list[str]:
    own = f"{os.getpid()}.json"
    try:
        names = os.listdir(path)
    except OSError:
        return []
    return [os.path.join(path, n) for n in names if n.endswith(".json") and n != own]


def _peer_snapshots() -> list[dict[str, Any]]:
    """Snapshots published by other live processes sharing this parent's directory."""
    path = _state_dir()
    if not path:
        return []
    snapshots = (_read_snapshot(f) for f in _peer_files(path))
    return [data for data in snapshots if _is_live(data)]


def _is_live(data: Optional[dict[str, Any]]) -> bool:
    return data is not None and _pid_alive(int(data.get("pid") or 0))


def reset() -> None:
    """Forget all state in this process (tests and full model reloads)."""
    with _LOCK:
        _COOLDOWNS.clear()
        _ACTIVE.clear()
        _FALLBACK.clear()
        _FALLBACK_LOADED.clear()
        _DETECTION_SLOTS["semaphore"] = None
        _DETECTION_SLOTS["limit"] = 0
    _publish()
