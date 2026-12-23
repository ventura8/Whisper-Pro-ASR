"""Deterministic unit coverage for the isolated preprocessing stream worker."""

from __future__ import annotations

import threading

import pytest

from modules.core import utils as core_utils
from modules.inference.pipeline import preprocessing_worker, separation_progress


class _FakeManager:
    """Controllable preprocessor substitute used without ONNX or UVR."""

    def __init__(self, mode: str = "complete") -> None:
        self.mode = mode
        self.started = threading.Event()
        self.release = threading.Event()
        self.cancelled = threading.Event()
        self.calls: list[tuple[str, bool, str]] = []

    def preprocess_audio(self, audio_path, force=False, yield_cb=None, stage="Vocal Separation"):
        self.calls.append((audio_path, force, stage))
        if self.mode == "error":
            raise ValueError("manager failure")
        if self.mode == "blocked":
            self.started.set()
            assert self.release.wait(timeout=5), "test must release the fake manager"
            try:
                if yield_cb:
                    yield_cb()
            except separation_progress.Cancelled:
                self.cancelled.set()
                raise
        return f"{audio_path}.vocals.wav"


@pytest.fixture(name="fake_manager")
def _fake_manager(monkeypatch):
    """Install one fake manager and restore the global worker registry afterwards."""
    original_managers = dict(preprocessing_worker._MANAGERS)
    manager = _FakeManager()
    preprocessing_worker._MANAGERS.clear()
    monkeypatch.setitem(preprocessing_worker._MANAGERS, "test:0", manager)
    try:
        yield manager
    finally:
        preprocessing_worker._MANAGERS.clear()
        preprocessing_worker._MANAGERS.update(original_managers)


def test_separate_yields_result_for_completed_manager(fake_manager):
    """A completed manager emits exactly one terminal result with its output path."""
    events = list(preprocessing_worker._separate("test:0", "/tmp/clip.wav", force=True, stage="Isolation"))

    assert events == [{"event": "result", "path": "/tmp/clip.wav.vocals.wav"}]
    assert fake_manager.calls == [("/tmp/clip.wav", True, "Isolation")]


def test_separate_formats_manager_error_without_result_event(fake_manager):
    """Manager failures propagate with context and never masquerade as a result."""
    fake_manager.mode = "error"
    stream = preprocessing_worker._separate("test:0", "/tmp/broken.wav")

    with pytest.raises(RuntimeError, match="ValueError: manager failure"):
        next(stream)

    with pytest.raises(StopIteration):
        next(stream)


def test_separate_emits_heartbeat_while_manager_is_running(fake_manager, monkeypatch):
    """A blocked manager emits a tick before its controlled completion."""
    fake_manager.mode = "blocked"
    monkeypatch.setattr(preprocessing_worker, "_HEARTBEAT_SEC", 0.001)
    stream = preprocessing_worker._separate("test:0", "/tmp/long.wav")

    assert next(stream)["event"] == "tick"
    assert fake_manager.started.is_set()
    fake_manager.release.set()
    # The heartbeat is 1 ms, so a busy machine can emit more ticks between release and the
    # result; what matters is that the result comes, once, and last.
    rest = list(stream)
    assert rest[-1] == {"event": "result", "path": "/tmp/long.wav.vocals.wav"}
    assert all(event["event"] == "tick" for event in rest[:-1])


def test_closing_separation_stream_aborts_the_manager_yield_callback(fake_manager, monkeypatch):
    """Closing the stream sets abort before the manager reaches its next yield boundary."""
    fake_manager.mode = "blocked"
    abort_set = threading.Event()
    real_threading = threading

    class _AbortEvent:
        def __init__(self) -> None:
            self._event = real_threading.Event()

        def is_set(self) -> bool:
            return self._event.is_set()

        def set(self) -> None:
            self._event.set()
            abort_set.set()

    class _ThreadingWithFakeEvent:
        """The real threading module with only Event swapped out.

        Listing the substitutes explicitly (Event plus Thread) silently removed every other
        attribute, so any later use of threading.Lock or threading.current_thread inside the
        worker would fail as a missing attribute rather than doing what it does in
        production. Delegating the rest keeps the substitution to the one name it is about.
        Patched on the module under test, never on the real threading module, which pytest
        and its own threads are using at the same time.
        """

        Event = _AbortEvent

        def __getattr__(self, name):
            return getattr(real_threading, name)

    monkeypatch.setattr(preprocessing_worker, "threading", _ThreadingWithFakeEvent())
    monkeypatch.setattr(preprocessing_worker, "_HEARTBEAT_SEC", 0.001)
    stream = preprocessing_worker._separate("test:0", "/tmp/cancel.wav")

    assert next(stream)["event"] == "tick"
    assert fake_manager.started.is_set()
    closer = real_threading.Thread(target=stream.close, daemon=True)
    closer.start()
    assert abort_set.wait(timeout=1)
    fake_manager.release.set()
    closer.join(timeout=1)

    assert not closer.is_alive(), "stream closure must not strand the worker thread"
    assert fake_manager.cancelled.is_set()


class _WritingManager:
    """Writes a prep copy and a stem the way the real manager does: both tracked in this process."""

    def __init__(self, tmp_path, fail: bool = False) -> None:
        self.tmp_path, self.fail = tmp_path, fail

    def preprocess_audio(self, audio_path, force=False, yield_cb=None, stage="Vocal Separation"):
        prep = self.tmp_path / "tmpprep.wav"
        prep.write_bytes(b"prep")
        core_utils.track_file(str(prep))
        if self.fail:
            raise ValueError("separation failed")
        stem = self.tmp_path / "tmpprep_(Vocals).wav"
        stem.write_bytes(b"stem")
        core_utils.track_file(str(stem))
        return str(stem)


@pytest.fixture(name="writing_manager")
def _writing_manager(monkeypatch, tmp_path):
    original = dict(preprocessing_worker._MANAGERS)
    manager = _WritingManager(tmp_path)
    preprocessing_worker._MANAGERS.clear()
    monkeypatch.setitem(preprocessing_worker._MANAGERS, "test:0", manager)
    try:
        yield manager
    finally:
        preprocessing_worker._MANAGERS.clear()
        preprocessing_worker._MANAGERS.update(original)


def test_the_prep_copy_is_removed_and_the_returned_stem_kept(writing_manager, tmp_path):
    """The 44.1 kHz copy leaked once per isolated request: nothing in the worker removed it."""
    source = tmp_path / "audio.wav"
    source.write_bytes(b"source")
    events = list(preprocessing_worker._separate("test:0", str(source)))
    assert events == [{"event": "result", "path": str(tmp_path / "tmpprep_(Vocals).wav")}]
    assert not (tmp_path / "tmpprep.wav").exists()
    assert (tmp_path / "tmpprep_(Vocals).wav").exists()
    assert source.exists()


def test_a_failed_separation_removes_everything_it_wrote(writing_manager, tmp_path):
    writing_manager.fail = True
    source = tmp_path / "audio.wav"
    source.write_bytes(b"source")
    with pytest.raises(RuntimeError, match="separation failed"):
        list(preprocessing_worker._separate("test:0", str(source)))
    assert not (tmp_path / "tmpprep.wav").exists()
    assert source.exists()


def test_remove_intermediates_keeps_what_it_is_told_and_tolerates_missing_files(tmp_path):
    keep, gone = tmp_path / "keep.wav", tmp_path / "gone.wav"
    keep.write_bytes(b"k")
    gone.write_bytes(b"g")
    preprocessing_worker.remove_intermediates([str(keep), str(gone), str(tmp_path / "missing.wav"), None], keep=(str(keep), None))
    assert keep.exists()
    assert not gone.exists()


def test_a_stem_the_parent_never_received_is_removed(writing_manager, tmp_path, monkeypatch):
    """The stream closed (a cancel) before the result went out: nobody else knows the stem, so it goes."""
    monkeypatch.setattr(preprocessing_worker, "_HEARTBEAT_SEC", 0.01)
    real = writing_manager.preprocess_audio
    started = threading.Event()
    release = threading.Event()

    def slow(*args, **kwargs):
        """Hold separation until the test has observed a heartbeat."""
        started.set()
        assert release.wait(timeout=5), "test must release the fake manager"
        return real(*args, **kwargs)

    writing_manager.preprocess_audio = slow
    source = tmp_path / "audio.wav"
    source.write_bytes(b"source")
    stream = preprocessing_worker._separate("test:0", str(source))
    assert next(stream)["event"] == "tick"
    assert started.wait(timeout=5)
    closer = threading.Thread(target=stream.close)
    closer.start()
    release.set()
    closer.join(timeout=5)
    assert not closer.is_alive()
    assert not (tmp_path / "tmpprep_(Vocals).wav").exists()
    assert not (tmp_path / "tmpprep.wav").exists()
    assert source.exists()
