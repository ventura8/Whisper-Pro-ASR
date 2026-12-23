"""Shared monitoring I/O helpers.

The task history, the statistics and the telemetry are the user's and must never be lost. A file
that cannot be parsed is moved aside instead of being treated as empty, because the next save
would replace it. A save reaches the disk before it takes the old file's place.
"""

import errno
import json
import logging
import os
import threading
import time
from typing import Any, Optional

from modules.monitoring import handled

logger = logging.getLogger(__name__)
_DAMAGED = ".damaged-"
#: How a system says that it cannot open or sync a directory: Windows, and some network shares.
_NO_DIRECTORY_SYNC = {errno.EACCES, errno.EPERM, errno.EISDIR, errno.EINVAL, errno.ENOTSUP, errno.ENOSYS}

#: Held while a file is moved aside or replaced, so neither acts on what the other just changed.
_FILES_LOCK = threading.RLock()
#: Damaged files that could not be moved aside yet. No save may replace them before that.
_NOT_KEPT_YET: set[str] = set()


def is_missing(path: str) -> bool:
    """Whether there is no such file. ``os.path.exists`` also says so when the storage fails."""
    try:
        os.stat(path)
    except FileNotFoundError:
        return True
    except OSError:
        return False
    return False


def load_json_list_file(path: str, *, owned: bool = False) -> Optional[list[Any]]:
    """Load a JSON list from disk, returning None when missing or invalid.

    ``owned`` is for a file this service also saves. Invalid content is then kept in a copy
    beside it, and a file that exists but cannot be read raises ``OSError``: the caller must
    not save over what it could not see.
    """
    try:
        return _parsed_list(path, owned)
    except FileNotFoundError:
        return None
    except OSError as exc:
        handled.record("storage.read", exc)
        if owned:
            raise
        return None


def load_json_dict_file(path: str, *, owned: bool = False) -> Optional[dict[str, Any]]:
    """The same as :func:`load_json_list_file` for the statistics, a JSON object."""
    try:
        loaded, version = _parsed(path)
    except OSError as exc:
        handled.record("storage.analytics_read", exc)
        if owned:
            raise
        return None
    if isinstance(loaded, dict):
        return loaded
    if owned:
        keep_damaged_or_later(path, version)
    return None


def _parsed_list(path: str, owned: bool) -> Optional[list[Any]]:
    loaded, version = _parsed(path)
    if isinstance(loaded, list):
        return loaded
    if owned and not keep_damaged(path, version):
        return _parsed_list(path, owned)  # another thread replaced it with a good one meanwhile
    return None


def _version(stat: os.stat_result) -> tuple[int, int, int]:
    return stat.st_ino, stat.st_mtime_ns, stat.st_size


def _parsed(path: str) -> tuple[Any, tuple[int, int, int]]:
    """The file's JSON, or None when it is not JSON, and which version of the file it was."""
    with open(path, "r", encoding="utf-8") as f:
        version = _version(os.fstat(f.fileno()))
        try:
            return json.load(f), version
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            handled.record("storage.read", exc)
            return None, version


def keep_damaged(path: str, version: Optional[tuple[int, int, int]] = None) -> bool:
    """Move a file aside so that no later save can replace it.

    False when there was nothing to move: it is gone, or no longer the ``version`` that was read.
    """
    kept = f"{path}{_DAMAGED}{time.time_ns()}"
    with _FILES_LOCK:
        try:
            if version not in (None, _version(os.stat(path))):
                return False
            os.replace(path, kept)
        except FileNotFoundError:
            return False
        _sync_directory(os.path.dirname(path) or ".")
    logger.error("[Storage] %s could not be used. It is kept as %s", path, os.path.basename(kept))
    return True


def keep_damaged_or_later(path: str, version: Optional[tuple[int, int, int]] = None) -> None:
    """:func:`keep_damaged` for a reader that must answer: if it fails, the next save tries again."""
    try:
        keep_damaged(path, version)
    except OSError as exc:
        handled.record("storage.keep_damaged", exc)
        _NOT_KEPT_YET.add(path)


def put_in_place(temporary: str, path: str) -> None:
    """Replace ``path`` with a finished file, once a damaged one has been moved aside."""
    with _FILES_LOCK:
        if path in _NOT_KEPT_YET:
            keep_damaged(path)
            _NOT_KEPT_YET.discard(path)
        os.replace(temporary, path)
        _sync_directory(os.path.dirname(path) or ".")


def _sync_directory(directory: str) -> None:
    """Make a rename survive a power cut. A failing disk raises, so the save is not taken as done.

    A directory that may be written but not opened is excused on every system: the file is in
    place by then, and an error would report a good save as failed, on every save.
    """
    try:
        handle = os.open(directory, os.O_RDONLY)
        try:
            os.fsync(handle)
        finally:
            os.close(handle)
    except OSError as exc:
        if exc.errno not in _NO_DIRECTORY_SYNC:
            raise


def remove_damaged(path: str) -> None:
    """Delete the kept copies of ``path``, when the user clears that data."""
    for kept in damaged_copies(path):
        os.remove(kept)


def damaged_copies(path: str) -> list[str]:
    """The kept copies of ``path``. A directory that cannot be listed raises: "none" would be a guess."""
    folder, name = os.path.split(path)
    try:
        names = os.listdir(folder or ".")
    except FileNotFoundError:
        return []
    return [os.path.join(folder, found) for found in names if found.startswith(f"{name}{_DAMAGED}")]


def save_json(path: str, data: Any) -> None:
    """Replace ``path`` with ``data``, whole or not at all: a power cut leaves the old file or the new one."""
    tmp_file = f"{path}.tmp"
    with open(tmp_file, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    put_in_place(tmp_file, path)
