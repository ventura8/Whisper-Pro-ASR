"""What a vocal separation has finished, kept while a priority task interrupts it.

A pause cancels the worker's separation, and the next attempt used to begin again. Separation
could also only stop between chunks, ten minutes of audio each by default, so a pause waited for
the chunk or killed the worker after 30 seconds. Detections that kept arriving faster than one
chunk took meant a transcription never got past its first chunk.

Two things are remembered, both by content, so a repeated attempt gives the same samples:

* **Steps.** An MDX model turns a few seconds of audio into a few seconds of output, and the
  output depends on nothing else. The steps of the unfinished chunk stay in memory, and a pause
  is noticed before each one.
* **Chunks.** The stems of finished chunks are moved out of the library's temporary directory
  before it is deleted, and handed back on the next attempt.

An attempt that resumes may be paused again only after it has added something. Otherwise steady
detections could still stop it: preparing the audio takes seconds on a film.

Only the isolated worker uses this. An in-process separation waits inside its yield callback and
loses nothing. Imported before the worker's device visibility is set: standard library and
``file_lease`` only.
"""

from __future__ import annotations

import contextlib
import hashlib
import logging
import os
import shutil
import tempfile
import threading
import time
import uuid
from collections import OrderedDict
from typing import Any, Callable, Iterator

from modules.core import file_lease

logger = logging.getLogger(__name__)

#: Names the stems kept across a pause, so the stale-file purge can find those of a dead worker.
#: The temporary directory can be shared, so it carries the service's name.
KEPT_PREFIX = "whisper-pro-asr-uvr-part-"

#: New work a resumed attempt does before it can be paused again.
MIN_NEW_WORK_SEC = 10.0

#: Memory for the steps of one chunk. The default chunk needs about 280 MB. With chunking turned
#: off, a long file stops being remembered here. After one pause the rest then runs uninterrupted.
MAX_STEP_BYTES = 512 * 1024 * 1024

_CURRENT = threading.local()


class Cancelled(Exception):
    """Raised inside the separation when the parent cancels it."""


class Progress:
    """The finished work of one separation, across all of its attempts."""

    def __init__(self) -> None:
        self._steps: dict[bytes, Any] = {}
        self._step_bytes = 0
        self._chunks: dict[bytes, list[str]] = {}
        self._kept: list[str] = []
        self._leases = file_lease.Leases()
        self._stopped: Callable[[], bool] = lambda: False
        self._new_work_sec = 0.0
        self.may_pause = True

    def attempt(self, stopped: Callable[[], bool], *, resumed: bool) -> None:
        """Start an attempt that ends when ``stopped`` says so."""
        self._stopped = stopped
        self._new_work_sec = 0.0
        self.may_pause = not resumed

    def check(self) -> None:
        """Stop here if the parent cancelled, taking the finished chunks to safety first."""
        if self._stopped():
            self._keep_chunks()
            raise Cancelled()

    def step(self, audio: Any, compute: Callable[[], Any]) -> Any:
        """The model's output for ``audio``. A copy is kept: the library changes it in place."""
        self.check()
        key = _digest(audio.detach().cpu().numpy().tobytes())
        if key in self._steps:
            return self._steps[key].copy()
        started = time.monotonic()
        output = compute()
        if self._remember_step(key, output):  # what the next attempt repeats is no progress
            self._new_work_sec += time.monotonic() - started
        self.may_pause = self.may_pause or self._new_work_sec >= MIN_NEW_WORK_SEC
        return output

    def _remember_step(self, key: bytes, output: Any) -> bool:
        if self._step_bytes + output.nbytes > MAX_STEP_BYTES:
            return False
        self._steps[key] = output.copy()
        self._step_bytes += output.nbytes
        return True

    def chunk(self, path: str, compute: Callable[[], list[str]]) -> list[str]:
        """The stems of the chunk at ``path``."""
        with open(path, "rb") as handle:
            key = hashlib.file_digest(handle, "blake2b").digest()
        if not self._has_stems(key):
            folder = os.path.dirname(path)
            self._chunks[key] = [os.path.join(folder, stem) for stem in compute()]
            self._steps.clear()
            self._step_bytes = 0
            self.may_pause = True
        return list(self._chunks[key])

    def _has_stems(self, key: bytes) -> bool:
        """An attempt that failed instead of being paused took its stems with it, and a retry follows."""
        stems = self._chunks.get(key)
        return stems is not None and all(os.path.exists(stem) for stem in stems)

    def _keep_chunks(self) -> None:
        kept = {}
        for key, stems in self._chunks.items():
            try:
                kept[key] = [self._keep(stem) for stem in stems]
            except OSError as exc:
                logger.warning("[UVR] A finished chunk could not be kept and will be separated again: %s", exc)
        self._chunks = kept

    def _keep(self, stem: str) -> str:
        if stem in self._kept:
            return stem
        # The library reads the stem's name from the file name, so the original one stays in it.
        target = os.path.join(tempfile.gettempdir(), f"{KEPT_PREFIX}{uuid.uuid4().hex}-{os.path.basename(stem)}")
        self._kept.append(target)
        shutil.move(stem, target)
        return self._leases.hold(target)

    def discard(self) -> None:
        """Forget everything and delete the kept stems."""
        self._leases.release()
        for path in self._kept:
            with contextlib.suppress(OSError):
                os.remove(path)
        self._kept.clear()
        self._chunks.clear()
        self._steps.clear()


class Store:
    """The interrupted separations of one worker, by source file."""

    def __init__(self) -> None:
        self._items: OrderedDict[tuple, Progress] = OrderedDict()

    @contextlib.contextmanager
    def attempt(self, source: str, stopped: Callable[[], bool], *, limit: int) -> Iterator[Progress]:
        """Progress for one attempt at ``source``: kept if it is cancelled, discarded otherwise.

        At most ``limit`` stay, because a request that is given up while paused never comes back.
        """
        key = _identity(source)
        found = self._items.pop(key, None)
        progress = found or Progress()
        progress.attempt(stopped, resumed=found is not None)
        _CURRENT.progress = progress
        kept = False
        try:
            yield progress
        except Cancelled:
            self._items[key], kept = progress, True
            self._shrink(limit)
            raise
        finally:
            _CURRENT.progress = None
            if not kept:
                progress.discard()

    def _shrink(self, limit: int) -> None:
        while len(self._items) > limit:
            self._items.popitem(last=False)[1].discard()

    def clear(self) -> None:
        """Discard every interrupted separation."""
        while self._items:
            self._items.popitem()[1].discard()


def _digest(data: bytes) -> bytes:
    return hashlib.blake2b(data, digest_size=32).digest()


def _identity(source: str) -> tuple:
    """The file and its content's age and size, so a reused name is not taken for the same audio."""
    try:
        stat = os.stat(source)
    except OSError:
        return (source, 0, 0)
    return (source, stat.st_mtime_ns, stat.st_size)


def _current() -> Progress | None:
    return getattr(_CURRENT, "progress", None)


def separate_chunk(path: str, compute: Callable[[], list[str]], *, is_chunk: bool) -> list[str]:
    """``compute()``, or the stems an earlier attempt made of the same chunk."""
    progress = _current()
    if progress is None or not is_chunk:
        return compute()
    return progress.chunk(path, compute)


def remember_steps(separator: Any) -> None:
    """Make the separator's model reuse finished steps. Other architectures keep whole chunks only."""
    model = getattr(separator, "model_instance", None)
    if _current() is None or not hasattr(model, "run_model") or hasattr(model, "_remembers_steps"):
        return
    setattr(model, "run_model", _remembering(model.run_model))
    setattr(model, "_remembers_steps", True)


def _remembering(run_model: Callable[..., Any]) -> Callable[..., Any]:
    def run(mix: Any, is_match_mix: bool = False) -> Any:
        progress = _current()
        if progress is None or is_match_mix:  # match mode only transforms the audio, no model runs
            return run_model(mix, is_match_mix=is_match_mix)
        return progress.step(mix, lambda: run_model(mix, is_match_mix=is_match_mix))

    return run
