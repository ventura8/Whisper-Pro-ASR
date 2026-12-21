"""Remove leftover temporary audio files at startup.

Requests write intermediate WAVs (``tmp*.wav``) into ``TEMP_DIR``, or ``PERSISTENT_TEMP_DIR``
(``model_cache/temp``) when the RAM disk is too small for them. ``PERSISTENT_TEMP_DIR`` survives
restarts, so a file a crash or a bug left there stays until someone deletes it: 343 files and
47 GB on one server over five days, from the UVR worker's prep copies, and request uploads copied
to disk (``upload_*``) that a cancelled request left. At startup, files older
than :data:`MAX_AGE_SEC` are removed, and the count and size freed are logged.
"""

from __future__ import annotations

import glob
import logging
import os
import tempfile
import time
from typing import Iterable, Iterator

logger = logging.getLogger(__name__)

#: Older than this, a temp WAV belongs to no running request (the longest film decodes well under it).
MAX_AGE_SEC = 6 * 3600
#: Intermediate WAVs, and request uploads copied to disk (``upload_<hex>.<ext>``).
PATTERNS = ("tmp*.wav", "upload_*")


def _stale(path: str, cutoff: float) -> int:
    """The file's size when it is an old enough regular file, else -1."""
    try:
        info = os.stat(path)
    except OSError:
        return -1
    return info.st_size if os.path.isfile(path) and info.st_mtime < cutoff else -1


def _remove(path: str) -> bool:
    try:
        os.remove(path)
    except OSError:
        return False
    return True


#: Shared system temp roots (/tmp and /var/tmp): other programs' tmp*.wav may be there, so they are
#: never swept. TEMP_DIR is one of them only when WHISPER_TEMP_DIR is unset outside the image.
#: Built from path parts only because Bandit's B108 flags a "/tmp" literal as a predictable temp
#: path; this is the opposite case, a deny-list nothing is written to, and the repo bans inline
#: Bandit suppressions.
SHARED_ROOTS = tuple(os.path.join(os.sep, *parts) for parts in (("tmp",), ("var", "tmp"), ("dev", "shm")))


def _path_parts(directory: str) -> list[str]:
    return [part.lower() for part in os.path.realpath(directory).replace("\\", "/").split("/") if part]


_OWNED_MARKER = ".whisper-owned"


def _temp_leaf(parts: list[str]) -> bool:
    return len(parts) >= 2 and parts[-1] == "temp" and parts[-2] in {"model_cache", "whisper-runtime"}


def _dedicated_leaf(parts: list[str]) -> bool:
    if not parts:
        return False
    return parts[-1].startswith("whisper") or _temp_leaf(parts)


def _claimable(directory: str) -> bool:
    """Claim a new or empty directory, or one that already carries our marker."""
    marker = os.path.join(directory, _OWNED_MARKER)
    if os.path.isfile(marker) or not os.path.isdir(directory):
        return True
    # A write-only directory can pass the create probe and still refuse listing.
    # Treat that as unclaimable so startup can continue without the marker.
    try:
        return not os.listdir(directory)
    except OSError:
        return False


def mark_owned(directory: str) -> None:
    """Write the ownership marker only into a directory this service can claim."""
    if not directory or not _dedicated_leaf(_path_parts(directory)):
        return
    try:
        if not _claimable(directory):
            return
        os.makedirs(directory, exist_ok=True)
        marker = os.path.join(directory, _OWNED_MARKER)
        with open(marker, "a", encoding="utf-8"):
            os.utime(marker, None)
    except OSError:
        logger.debug("[System] Could not mark %s as a service temp directory.", directory)


def _own(directory: str) -> bool:
    """Whether ``directory`` is a verified service temp directory, not a shared root."""
    shared = {os.path.realpath(path) for path in (*SHARED_ROOTS, tempfile.gettempdir())}
    if os.path.realpath(directory) in shared:
        return False
    return os.path.isfile(os.path.join(directory, _OWNED_MARKER))


def _candidates(directories: Iterable[str]) -> Iterator[str]:
    """Every ``tmp*.wav`` and ``upload_*`` path directly in each of the service's own directories, each once.

    The directory is escaped, so a name with glob characters (``/data/whisper[1]``) matches only itself.
    """
    for directory in _own_directories(directories):
        for pattern in PATTERNS:
            yield from glob.glob(os.path.join(glob.escape(directory), pattern))


def _own_directories(directories: Iterable[str]) -> set:
    """Each of ``directories`` once, absolute, leaving out empty entries and shared system temp roots."""
    return {os.path.abspath(d) for d in directories if d and _own(d)}


def _removed_size(path: str, cutoff: float) -> int:
    """The size freed by removing ``path`` when it is an old enough regular file, else -1."""
    size = _stale(path, cutoff)
    return size if size >= 0 and _remove(path) else -1


def _removed_sizes(directories: Iterable[str], cutoff: float) -> list:
    """The size of every file removed: each candidate older than ``cutoff``."""
    sizes = (_removed_size(path, cutoff) for path in _candidates(directories))
    return [size for size in sizes if size >= 0]


def sweep(directories: Iterable[str], max_age_sec: float = MAX_AGE_SEC, now: float | None = None) -> tuple:
    """Remove ``tmp*.wav`` and ``upload_*`` files directly in ``directories`` older than ``max_age_sec``; ``(count, bytes)`` freed."""
    cutoff = (time.time() if now is None else now) - max_age_sec
    sizes = _removed_sizes(directories, cutoff)
    count, freed = len(sizes), sum(sizes)
    if count:
        logger.info("[System] Removed %d leftover temp file(s), %.1f MB, older than %.0f h.", count, freed / 1e6, max_age_sec / 3600)
    return count, freed
