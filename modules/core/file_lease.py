"""Keep a file another task is still reading out of reach of the cache purges.

A paused transcription keeps the path of its separated vocals and opens it again when it
resumes. The preprocessing cache is purged by age whenever any separation starts -- the
priority task that caused the pause included, and usually in another process -- so vocals
more than an hour old were deleted under the paused task, whose resume then failed with
ffmpeg's exit 254 (no such file). Age cannot tell a leak from a long film.

A lease is a shared ``flock`` on the file itself. The kernel shares it between processes and
drops it when its holder exits, so a crash leaves nothing locked and a real leak is still
removed. Where ``flock`` does not exist (Windows) a file's use cannot be ruled out, so the
purges leave it alone.
"""

from __future__ import annotations

import contextlib
import importlib
import logging
import os
import time
from typing import IO, Any, Iterator

logger = logging.getLogger(__name__)


def _load_fcntl() -> Any:
    try:
        return importlib.import_module("fcntl")
    except ImportError:
        return None


_FCNTL = _load_fcntl()

#: A purge holds its lock only while it removes the file, so a refused lease is tried again.
_ATTEMPTS = 25
_RETRY_SEC = 0.02


class Leases:
    """The files one task holds, released together."""

    def __init__(self) -> None:
        self._handles: list[IO[bytes]] = []

    def hold(self, path: str) -> str:
        """Lease ``path`` and return it.

        A purge that is removing the file right now is waited for, so afterwards the file is
        either protected or already gone, and its reader finds that out at once. A filesystem
        without locks leaves the file unprotected.
        """
        if _FCNTL is None:
            return path
        try:
            self._handles.append(_shared(path))
        except OSError as exc:
            logger.debug("[System] Could not lease %s: %s", path, exc)
        return path

    def release(self) -> None:
        """Drop every lease."""
        while self._handles:
            self._handles.pop().close()


@contextlib.contextmanager
def scope() -> Iterator[Leases]:
    """Leases that end with the block, however it ends."""
    leases = Leases()
    try:
        yield leases
    finally:
        leases.release()


def _shared(path: str) -> IO[bytes]:
    for _ in range(_ATTEMPTS - 1):
        with contextlib.suppress(BlockingIOError):
            return _locked(path, _FCNTL.LOCK_SH)
        time.sleep(_RETRY_SEC)
    return _locked(path, _FCNTL.LOCK_SH)


def _locked(path: str | os.PathLike, mode: int) -> IO[bytes]:
    """``path`` opened and locked without waiting; closing the handle releases the lock.

    NFS grants an exclusive lock only on a handle open for writing; nothing is written.
    """
    with contextlib.ExitStack() as stack:
        handle = stack.enter_context(open(path, "r+b" if mode == _FCNTL.LOCK_EX else "rb"))
        _FCNTL.flock(handle, mode | _FCNTL.LOCK_NB)
        stack.pop_all()
    return handle


def remove_if_unused(path: str | os.PathLike) -> bool:
    """Remove ``path`` unless a task holds it; whether it was removed.

    The exclusive lock is kept across the removal, so a lease cannot begin in between.
    """
    if _FCNTL is None:
        return False
    try:
        with _locked(path, _FCNTL.LOCK_EX):
            os.remove(path)
    except OSError as exc:  # BlockingIOError: a task holds it. Otherwise it could not be removed.
        logger.debug("[System] Kept %s: %s", path, exc)
        return False
    return True
