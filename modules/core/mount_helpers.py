"""Filesystem mount discovery and writable directory resolution helpers."""

import logging
import os
import re
import shutil
import tempfile

logger = logging.getLogger(__name__)


def is_path_writable(path: str) -> bool:
    """Return True when a directory allows create+delete operations."""
    try:
        # Creating the file proves create; leaving the block closes it, which deletes it
        # (TemporaryFile semantics) and so proves delete. The flush is the only I/O needed.
        with tempfile.TemporaryFile(dir=path) as probe:
            probe.flush()
        return True
    except OSError:
        return False


def _try_candidate_dir(candidate: str) -> bool:
    if not candidate:
        return False
    try:
        os.makedirs(candidate, exist_ok=True)
    except OSError:
        return False
    return is_path_writable(candidate)


def _ensure_fallback_writable(label: str, fallback: str) -> str:
    try:
        os.makedirs(fallback, exist_ok=True)
    except OSError as exc:
        raise RuntimeError(f"[Config] {label} fallback directory {fallback} could not be created: {exc}") from exc

    if not is_path_writable(fallback):
        raise RuntimeError(f"[Config] {label} fallback directory {fallback} is not writable.")

    logger.warning("[Config] %s directory is not writable. Falling back to %s", label, fallback)
    return fallback


def resolve_writable_dir(label: str, candidates: list[str], fallback: str) -> str:
    """Pick the first writable directory from candidates, else use fallback."""
    for candidate in candidates:
        if _try_candidate_dir(candidate):
            return candidate

    return _ensure_fallback_writable(label, fallback)


def get_custom_mount_points() -> list[str]:
    """Discover the non-system mount points this container has, from /proc/mounts.

    Discovery only. Whether these become approved roots for caller-supplied ``local_path``
    reads is the caller's decision -- see ``config_paths._auto_approved_mount_roots``, which
    applies ``WHISPER_AUTO_APPROVE_MOUNTS`` and logs what it admitted. This docstring used to
    say "to automatically approve volumes", which described a policy that no longer lives
    here and read as though the grant were unconditional.
    """
    if not os.path.exists("/proc/mounts"):
        return []
    try:
        system_roots = _system_mount_roots()
        return _read_custom_mount_points(system_roots)
    except (OSError, ValueError, IndexError):
        return []


def _system_mount_roots() -> set[str]:
    return {
        "/",
        "/proc",
        "/sys",
        "/dev",
        "/run",
        "/boot",
        "/lib",
        "/lib64",
        "/bin",
        "/sbin",
        "/usr",
        "/var",
        "/etc",
        "/root",
        "/home",
        tempfile.gettempdir(),
        "/sys/firmware",
    }


def _read_custom_mount_points(system_roots: set[str]) -> list[str]:
    mounts = []
    with open("/proc/mounts", "r", encoding="utf-8") as f:
        for line in f:
            mount_point = _extract_mount_point(line)
            if mount_point and _is_custom_mount_point(mount_point, system_roots):
                mounts.append(mount_point)
    return mounts


def _extract_mount_point(line: str) -> str | None:
    parts = line.split()
    if len(parts) >= 2:
        raw = parts[1]
        # Decode octal escapes written by the kernel (e.g. \040 for space)
        return re.sub(r"\\([0-7]{3})", lambda m: chr(int(m.group(1), 8)), raw)
    return None


def _is_custom_mount_point(mount_point: str, system_roots: set[str]) -> bool:
    if mount_point in system_roots:
        return False
    if any(mount_point.startswith(root + "/") for root in system_roots):
        return False
    if mount_point.endswith(("/hosts", "/hostname", "/resolv.conf")):
        return False
    return True


def ensure_dir_best_effort(path: str) -> str:
    """Create ``path`` when possible; return it even if creation fails."""
    try:
        os.makedirs(path, exist_ok=True)
    except OSError:
        pass
    return path


def owned_temp_fallback() -> str:
    """Last-resort whisper-owned directory when configured temp dirs are unwritable.

    Never publish bare ``tempfile.gettempdir()`` (usually ``/tmp``) as ``TEMP_DIR``.
    That value feeds ``get_approved_roots()`` for caller ``local_path`` / ``video_file``
    and cleanup keyed off ``TEMP_DIR``, so allowlisting the shared system temp root
    would expose unrelated files. Keep the boundary to a dedicated subdirectory.
    """
    return ensure_dir_best_effort(os.path.join(tempfile.gettempdir(), "whisper-runtime", "temp"))


def _persistent_or_owned_temp(resolved_persistent: str) -> str:
    """Use persistent temp when it is writable; otherwise a whisper-owned directory.

    Returning an unwritable persistent path used to surface as PermissionError on the
    first NamedTemporaryFile of language detection, and as a failed upload materialize.
    """
    if is_path_writable(resolved_persistent) or _try_candidate_dir(resolved_persistent):
        return resolved_persistent
    owned = owned_temp_fallback()
    _try_candidate_dir(owned)
    logger.warning("[Config] Persistent temp %s is not writable; using %s.", resolved_persistent, owned)
    return owned


def _fallback_unwritable_temp(resolved_temp: str, resolved_persistent: str) -> str:
    chosen = _persistent_or_owned_temp(resolved_persistent)
    logger.warning(
        "[Config] Temp directory %s is not writable; falling back to %s (compose should mount /tmp/whisper as tmpfs with mode=1777).",
        resolved_temp,
        chosen,
    )
    return chosen


def _select_temp_by_free_space(resolved_temp: str, resolved_persistent: str, threshold: int) -> str:
    """Prefer tmpfs when it clears ``threshold``; otherwise return persistent temp."""
    try:
        free = shutil.disk_usage(resolved_temp).free
        if free >= threshold:
            return resolved_temp
        logger.debug(
            "[Config] tmpfs free space (%d MB) below threshold (%d MB) — falling back to persistent temp dir.",
            free // (1024 * 1024),
            threshold // (1024 * 1024),
        )
        persistent_free = shutil.disk_usage(resolved_persistent).free
        if persistent_free < threshold:
            # Warn, do not raise. This function only *selects* a directory, and it is
            # called while resolving config on the request path -- raising here turned
            # a capacity warning into a hard failure for every request. The threshold
            # is also max(min_free, 1.5x required): it is desired headroom, not the
            # space the work actually needs, so being under it does not mean the write
            # would fail. Let the write fail with a real ENOSPC if it truly cannot fit,
            # which says what was actually being written.
            logger.warning(
                "[Config] Neither temp directory has the preferred %d MB free (tmpfs %d MB, persistent %d MB); "
                "using the persistent directory anyway.",
                threshold // (1024 * 1024),
                free // (1024 * 1024),
                persistent_free // (1024 * 1024),
            )
        return _persistent_or_owned_temp(resolved_persistent)
    except OSError:
        return _persistent_or_owned_temp(resolved_persistent)


def resolve_temp_dir(temp_dir: str, persistent_dir: str, min_free_bytes: int, required_bytes: int = 0) -> str:
    """Return the best temp directory based on writability and available tmpfs disk space.

    Writability is checked first. An unwritable ``TEMP_DIR`` (common when a Portainer/
    Compose stack sets ``WHISPER_TEMP_DIR=/tmp/whisper`` but omits the ``tmpfs`` mount
    with ``mode=1777`` that the repo compose ships) used to pass the free-space check
    and then silently fail every upload materialization as "No audio source provided".
    Falling back to the persistent directory here keeps the Bazarr upload path working
    without media mounts -- mounts remain an optional zero-copy optimisation.
    """
    resolved_temp = os.path.abspath(temp_dir)
    resolved_persistent = os.path.abspath(persistent_dir)
    if not is_path_writable(resolved_temp):
        return _fallback_unwritable_temp(resolved_temp, resolved_persistent)
    headroom_bytes = int(required_bytes * 1.5) if required_bytes > 0 else 0
    threshold = max(min_free_bytes, headroom_bytes)
    return _select_temp_by_free_space(resolved_temp, resolved_persistent, threshold)
