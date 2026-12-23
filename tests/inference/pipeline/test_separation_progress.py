"""A vocal separation interrupted again and again still ends, with the samples it would have had.

``_Separator`` stands in for audio-separator with the parts that matter here: it splits a file
into chunks in a temporary directory it always deletes, runs its model over overlapping steps,
and changes the model's output in place.
"""

from __future__ import annotations

import os
import shutil
import tempfile
import threading
from pathlib import Path
from unittest import mock

import numpy as np
import pytest

from modules.inference.pipeline import preprocessing, preprocessing_worker, separation_progress
from modules.inference.pipeline.preprocessing import helpers
from tests.polling_helpers import poll_until

CHUNK, STEP, CHUNKS = 40, 4, 3
STEPS = CHUNKS * CHUNK // STEP


class _Tensor:
    """The three calls made on a torch tensor."""

    def __init__(self, data):
        self._data = data

    def detach(self):
        """Itself: there is no graph."""
        return self

    def cpu(self):
        """Itself: it is already there."""
        return self

    def numpy(self):
        """The samples."""
        return self._data


class _Model:
    """Counts the steps that really ran."""

    def __init__(self, on_step):
        self.ran = 0
        self._on_step = on_step

    def run_model(self, mix, is_match_mix=False):
        """One step of the network."""
        self.ran += 1
        self._on_step()
        return mix.numpy() * (1.0 if is_match_mix else 0.5)


class _Separator:
    """audio-separator's chunk loop."""

    chunk_duration = CHUNK

    def __init__(self, model):
        self.model_instance = model
        self.output_dir = tempfile.gettempdir()

    def separate(self, path):
        """The public entry point."""
        return self._separate_file(path)

    def _separate_file(self, path, custom_output_names=None):
        assert custom_output_names is None
        samples = np.load(path)
        if self.chunk_duration and len(samples) > self.chunk_duration:
            return self._in_chunks(samples, path)
        out = []
        for start in range(0, len(samples), STEP):
            end = start + STEP
            part = self.model_instance.run_model(_Tensor(samples[start:end]))
            part *= 0.9
            out.append(part)
        return [self._save(Path(path).stem, np.concatenate(out))]

    def _save(self, stem, samples):
        name = f"{stem}_(Vocals).npy"
        np.save(os.path.join(self.output_dir, name), samples)
        return name

    def _in_chunks(self, samples, path):
        folder = tempfile.mkdtemp(prefix="audio-separator-chunks-")
        size, output_dir = self.chunk_duration, self.output_dir
        try:
            stems = []
            for index in range(0, len(samples), size):
                end = index + size
                chunk = os.path.join(folder, f"chunk_{index:04d}.npy")
                np.save(chunk, samples[index:end])
                self.chunk_duration, self.output_dir = None, folder
                try:
                    stems.extend(self._separate_file(chunk))
                finally:
                    self.chunk_duration, self.output_dir = size, output_dir
            merged = np.concatenate([np.load(os.path.join(folder, stem)) for stem in stems])
            return [self._save(Path(path).stem, merged)]
        finally:
            shutil.rmtree(folder)


class _Manager:
    """The part of PreprocessingManager that runs a separator."""

    def __init__(self, separator):
        self.separator = separator

    def preprocess_audio(self, audio_path, force=False, yield_cb=None, stage=""):
        """Separate through the same helper the real manager uses."""
        assert (force, stage) == (False, "Vocal Separation")
        yield_cb()
        stems, separator = helpers.separate_with_fallback(self.separator, None, audio_path, yield_cb=yield_cb)
        return os.path.join(separator.output_dir, stems[0])


@pytest.fixture(name="film")
def _film(tmp_path, monkeypatch):
    """A source of three chunks, with every temporary file under ``tmp_path``."""
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / "tmp"))
    (tmp_path / "tmp").mkdir()
    monkeypatch.setattr(helpers.utils, "get_audio_duration", lambda _path: float(CHUNK * CHUNKS))
    monkeypatch.setattr(separation_progress, "MIN_NEW_WORK_SEC", 0.0)
    path = tmp_path / "film.npy"
    np.save(path, np.arange(CHUNK * CHUNKS, dtype=np.float32))
    return str(path)


def _attempt(store, manager, film, stop_after):
    """One attempt, cancelled once ``stop_after`` new steps ran."""
    model = manager.separator.model_instance
    limit = model.ran + stop_after
    with store.attempt(film, lambda: model.ran >= limit, limit=1) as progress:
        return manager.preprocess_audio(film, yield_cb=progress.check, stage="Vocal Separation")


def _separated(film, stop_after):
    """The final samples, how often each step ran, and the number of pauses."""
    model = _Model(lambda: None)
    manager, store, pauses = _Manager(_Separator(model)), separation_progress.Store(), 0
    while True:
        try:
            return np.load(_attempt(store, manager, film, stop_after)), model.ran, pauses
        except separation_progress.Cancelled:
            pauses += 1
            assert pauses <= STEPS, "no progress"


@pytest.mark.parametrize("stop_after", [1, 3, 10, 13])
def test_steady_interruptions_cost_no_step_twice_and_change_no_sample(film, stop_after):
    """Before, a pause every few steps never let the first chunk finish."""
    expected, ran, pauses = _separated(film, stop_after=STEPS + 1)
    assert (ran, pauses) == (STEPS, 0)

    samples, ran, pauses = _separated(film, stop_after)

    assert pauses >= STEPS // stop_after - 1
    assert ran == STEPS
    np.testing.assert_array_equal(samples, expected)


def test_nothing_is_left_behind_once_it_is_done(film):
    """The kept chunks go with the separation; only its result stays."""
    _separated(film, stop_after=13)
    assert os.listdir(tempfile.gettempdir()) == ["film_(Vocals).npy"]


def test_a_kept_chunk_survives_the_cache_purge_until_it_is_discarded(film):
    """The priority task's own separation purges old files while this one is paused."""
    model = _Model(lambda: None)
    manager, store = _Manager(_Separator(model)), separation_progress.Store()
    with pytest.raises(separation_progress.Cancelled):
        _attempt(store, manager, film, stop_after=13)
    kept = list(Path(tempfile.gettempdir()).glob(f"{separation_progress.KEPT_PREFIX}*"))
    assert len(kept) == 1
    os.utime(kept[0], (0, 0))

    preprocessing.PreprocessingManager({"id": "CPU", "type": "CPU", "name": "CPU"})._purge_stale_cache()
    assert kept[0].exists()

    store.clear()
    assert not kept[0].exists()


def test_the_purge_removes_the_chunks_of_a_worker_that_died(film):
    """Its lease ended with it."""
    assert film
    leaked = Path(tempfile.gettempdir()) / f"{separation_progress.KEPT_PREFIX}1-chunk_0000_(Vocals).wav"
    leaked.write_bytes(b"x")
    os.utime(leaked, (0, 0))
    preprocessing.PreprocessingManager({"id": "CPU", "type": "CPU", "name": "CPU"})._purge_stale_cache()
    assert not leaked.exists()


def test_only_as_many_interrupted_separations_stay_as_can_come_back(film, tmp_path):
    """A request that is given up while it is paused is never resumed."""
    other = tmp_path / "other.npy"
    shutil.copy(film, other)
    manager, store = _Manager(_Separator(_Model(lambda: None))), separation_progress.Store()
    for path in (film, str(other)):
        with pytest.raises(separation_progress.Cancelled):
            _attempt(store, manager, path, stop_after=13)
    assert len(list(Path(tempfile.gettempdir()).glob(f"{separation_progress.KEPT_PREFIX}*"))) == 1


def test_a_chunk_that_cannot_be_kept_is_separated_again(film):
    """A full disk costs the chunk, not the request."""
    manager, store = _Manager(_Separator(_Model(lambda: None))), separation_progress.Store()
    with mock.patch.object(separation_progress.shutil, "move", side_effect=OSError("full")), pytest.raises(separation_progress.Cancelled):
        _attempt(store, manager, film, stop_after=13)
    assert np.load(_attempt(store, manager, film, stop_after=STEPS + 1)).shape == (CHUNK * CHUNKS,)


def test_a_failure_forgets_the_separation(film):
    """Only a pause is followed by another attempt."""
    store = separation_progress.Store()
    with pytest.raises(RuntimeError), store.attempt(film, lambda: False, limit=1):
        raise RuntimeError("device lost")
    with store.attempt(film, lambda: False, limit=1) as progress:
        assert progress.may_pause


def test_steps_beyond_the_memory_limit_are_not_kept(monkeypatch):
    """Chunking can be turned off; a whole film must not stay in memory."""
    monkeypatch.setattr(separation_progress, "MAX_STEP_BYTES", 16)
    progress, model = separation_progress.Progress(), _Model(lambda: None)
    parts = [_Tensor(np.full(4, value, dtype=np.float32)) for value in (1, 2)]
    for part in (*parts, *parts):
        progress.step(part, lambda part=part: model.run_model(part))
    assert model.ran == 3


def test_a_resumed_attempt_cannot_be_paused_before_it_added_something(monkeypatch):
    """Otherwise preparing the audio could be all that ever happens."""
    monkeypatch.setattr(separation_progress, "MIN_NEW_WORK_SEC", 5.0)
    clock = iter([0.0, 3.0, 10.0, 13.0])
    monkeypatch.setattr(separation_progress.time, "monotonic", lambda: next(clock))
    progress = separation_progress.Progress()
    progress.attempt(lambda: False, resumed=True)
    seen = [progress.may_pause]
    for value in (1, 2):
        progress.step(_Tensor(np.full(4, value, dtype=np.float32)), lambda: np.zeros(4, dtype=np.float32))
        seen.append(progress.may_pause)
    assert seen == [False, False, True]


def test_the_worker_continues_a_cancelled_separation(film, monkeypatch):
    """Through the worker's own stream: closed in the middle, then asked again."""
    monkeypatch.setattr(preprocessing_worker, "_HEARTBEAT_SEC", 0.001)
    reached = threading.Event()

    def hold_at_the_twelfth():
        if model.ran == 12:
            stopped = separation_progress._current()._stopped
            reached.set()
            assert poll_until(stopped, timeout=10)

    model = _Model(hold_at_the_twelfth)
    monkeypatch.setitem(preprocessing_worker._MANAGERS, "u", _Manager(_Separator(model)))
    stream = preprocessing_worker._separate("u", film)
    while not reached.is_set():
        assert next(stream)["event"] == "tick"
    stream.close()  # asks for the stop, which ends the step that is held, and waits for it
    assert model.ran == 12

    events = list(preprocessing_worker._separate("u", film))

    assert events[-1]["event"] == "result"
    assert model.ran == STEPS


def test_an_in_process_separation_is_unchanged(film):
    """It waits inside its yield callback and never starts again."""
    model = _Model(lambda: None)
    run_model = model.run_model
    _Manager(_Separator(model)).preprocess_audio(film, yield_cb=lambda: None, stage="Vocal Separation")
    assert model.run_model == run_model


def test_match_mode_is_not_a_step(monkeypatch):
    """It runs no model, and its output for the same audio differs."""
    model = _Model(lambda: None)
    monkeypatch.setattr(separation_progress._CURRENT, "progress", separation_progress.Progress(), raising=False)
    separation_progress.remember_steps(_Separator(model))
    audio = _Tensor(np.ones(4, dtype=np.float32))
    assert model.run_model(audio)[0] == 0.5
    assert model.run_model(audio, is_match_mix=True)[0] == 1.0


def test_a_missing_source_is_known_by_name():
    """The separation itself reports the missing file."""
    assert separation_progress._identity("/no/such/file") == ("/no/such/file", 0, 0)


def test_a_retry_after_a_failure_does_not_use_the_deleted_chunks(film):
    """The CPU fallback runs in the same attempt, after the library deleted its directory."""
    model = _Model(lambda: None)
    manager, store = _Manager(_Separator(model)), separation_progress.Store()

    def fail_in_the_second_chunk():
        if model.ran == 13:
            raise RuntimeError("device lost")

    model._on_step = fail_in_the_second_chunk
    with store.attempt(film, lambda: False, limit=1) as progress:
        with pytest.raises(RuntimeError, match="device lost"):
            manager.preprocess_audio(film, yield_cb=progress.check, stage="Vocal Separation")
        samples = np.load(manager.preprocess_audio(film, yield_cb=progress.check, stage="Vocal Separation"))
    np.testing.assert_array_equal(samples, _separated(film, stop_after=STEPS + 1)[0])


def test_work_that_is_not_remembered_does_not_allow_a_pause(monkeypatch):
    """The next attempt would repeat it, and steady detections would never let it end."""
    monkeypatch.setattr(separation_progress, "MAX_STEP_BYTES", 0)
    monkeypatch.setattr(separation_progress, "MIN_NEW_WORK_SEC", 0.0)
    progress = separation_progress.Progress()
    progress.attempt(lambda: False, resumed=True)
    progress._new_work_sec = -1.0
    progress.step(_Tensor(np.ones(4, dtype=np.float32)), lambda: np.zeros(4, dtype=np.float32))
    assert not progress.may_pause
