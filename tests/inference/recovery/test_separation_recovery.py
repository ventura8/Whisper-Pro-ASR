"""Vocal separation outlives a broken Intel GPU context.

ONNX Runtime raises it as ``Fail``, which is not a RuntimeError, so it passed every handler
by: no CPU retry ran, and the worker kept its broken context for the files after it.
"""

import os
from unittest import mock

import pytest

from modules.inference.engines import worker_channel
from modules.inference.pipeline import preprocessing, preprocessing_worker
from modules.inference.pipeline.preprocessing import isolated
from modules.inference.runtime import resumable_decode
from tests.inference.engines import prep_worker_fixtures
from tests.inference.recovery import worker

UNIT = {"id": "GPU.0", "type": "GPU", "name": "Intel GPU"}
_FAULTS_ENV = "RECOVERY_TEST_UVR_FAULTS"


class Fail(Exception):
    """ONNX Runtime's own error type."""


class _FaultyManager(preprocessing.PreprocessingManager):
    """The real manager and its real handlers, over a separation that fails on the GPU."""

    def __init__(self):
        self._unit, self._device_id, self._device_type, self.separator = UNIT, "GPU.0", "GPU", None

    def _purge_stale_cache(self):
        """There is no cache to purge."""

    def _run_preprocess_pipeline(self, audio_path, yield_cb=None, stage=""):
        del yield_cb, stage
        if self._device_type == "CPU":
            return f"{audio_path}.CPU.{os.getpid()}"
        faults = int(os.environ[_FAULTS_ENV])
        marker = f"{audio_path}.attempts"
        with open(marker, "a", encoding="utf-8") as handle:
            handle.write("x")
        if os.path.getsize(marker) <= faults:
            raise Fail(f"[ONNXRuntimeError] : 1 : FAIL : {worker.FAULT}")
        return f"{audio_path}.GPU.{os.getpid()}"


def _load(unit, env=None):
    del env
    getattr(preprocessing_worker, "_MANAGERS").setdefault(unit["id"], _FaultyManager())
    return unit["id"]


def faulty_worker_main(conn):
    """The real UVR worker with only the manager's construction replaced."""
    setattr(preprocessing_worker, "_load", _load)
    preprocessing_worker.worker_main(conn)


@pytest.fixture(name="channel")
def _channel(monkeypatch):
    channel = worker_channel.WorkerChannel(faulty_worker_main, name="uvr-recovery", log_tag="UVR", call_timeout_sec=60.0)
    monkeypatch.setitem(isolated._CHANNELS, "GPU", channel)
    yield channel
    channel.shutdown()


@pytest.mark.parametrize(("faults", "device"), [(1, "GPU"), (2, "CPU")])
def test_a_broken_context_is_replaced_then_left_for_the_cpu(channel, tmp_path, monkeypatch, faults, device):
    """A fresh worker is tried before the CPU, which is many times slower."""
    monkeypatch.setenv(_FAULTS_ENV, str(faults))
    monkeypatch.setattr(isolated.IsolatedPreprocessor, "_worker_env", lambda _self: {})
    source = str(tmp_path / "film.wav")
    result = isolated.IsolatedPreprocessor(UNIT).preprocess_audio(source, force=True)
    assert result.startswith(f"{source}.{device}.")
    assert (tmp_path / "film.wav.attempts").stat().st_size == 2
    assert channel.generation() == 1


def test_a_resumed_separation_does_not_replace_the_worker_again(channel, tmp_path, monkeypatch):
    """After a pause the same audio is asked for again, and the GPU is still broken."""
    monkeypatch.setenv(_FAULTS_ENV, "9")
    monkeypatch.setattr(isolated.IsolatedPreprocessor, "_worker_env", lambda _self: {})
    prep = isolated.IsolatedPreprocessor(UNIT)
    film = str(tmp_path / "film.wav")
    with prep.in_use():
        before_the_pause = prep.preprocess_audio(film, force=True)
        assert prep.preprocess_audio(film, force=True) == before_the_pause, "the CPU, in the same process"
    assert channel.generation() == 1
    prep.preprocess_audio(film, force=True)
    assert channel.generation() == 2, "the next file may try a fresh worker"


def test_a_pause_during_the_retry_does_not_earn_another_worker(channel, tmp_path, monkeypatch):
    """The fresh worker counts as used although its attempt never finished."""
    monkeypatch.setenv(_FAULTS_ENV, "9")
    monkeypatch.setattr(isolated.IsolatedPreprocessor, "_worker_env", lambda _self: {})
    stream, cpu_allowed, pauses = channel.stream, [], []

    def paused_on_the_second_attempt(cmd, **kwargs):
        cpu_allowed.append(kwargs["cpu_on_fault"])
        if len(cpu_allowed) == 2:
            raise resumable_decode._PausePending
        return stream(cmd, **kwargs)

    monkeypatch.setattr(channel, "stream", paused_on_the_second_attempt)
    film = str(tmp_path / "film.wav")
    prep = isolated.IsolatedPreprocessor(UNIT)
    result = resumable_decode.separate(prep, film, force=True, stage="UVR", preemption_check=lambda: pauses.append(1))
    assert result.startswith(f"{film}.CPU.")
    assert (cpu_allowed, len(pauses), channel.generation()) == ([False, True, True], 1, 1)


def test_in_process_separation_falls_back_to_the_cpu(tmp_path, monkeypatch):
    """There is no worker to replace on older Intel GPUs, which run UVR in this process."""
    monkeypatch.setenv(_FAULTS_ENV, "1")
    source = str(tmp_path / "film.wav")
    manager = _FaultyManager()
    assert manager.preprocess_audio(source, force=True).startswith(f"{source}.CPU.")
    assert manager.device_id == "GPU.0", "the next file tries the GPU again"


def test_an_unrelated_error_is_not_swallowed(tmp_path):
    """Only what the manager can answer stops here; a cancel must pass."""
    manager = _FaultyManager()
    with mock.patch.object(manager, "_run_preprocess_pipeline", side_effect=Fail("cancelled")), pytest.raises(Fail):
        manager.preprocess_audio(str(tmp_path / "film.wav"), force=True)


def test_only_an_idle_worker_gives_its_memory_back(monkeypatch):
    """Another task may be separating on it."""
    channel = worker_channel.WorkerChannel(prep_worker_fixtures.worker_main, name="uvr-idle", log_tag="UVR", call_timeout_sec=30.0)
    monkeypatch.setattr(isolated, "_CHANNELS", {"CPU": channel})
    try:
        isolated.release_idle()
        assert channel.generation() == 0, "nothing was running"
        channel.call("state", handle="none")
        with channel.lock:
            isolated.release_idle()
        assert channel.is_running()
        isolated.release_idle()
        assert not channel.is_running()
    finally:
        channel.shutdown()


@pytest.fixture(name="healthy")
def _healthy(monkeypatch):
    """A preprocessor over a real worker process with a stand-in for the model."""
    channel = worker_channel.WorkerChannel(prep_worker_fixtures.worker_main, name="uvr-claim", log_tag="UVR", call_timeout_sec=30.0)
    monkeypatch.setattr(isolated, "_CHANNELS", {"CPU": channel})
    yield isolated.IsolatedPreprocessor(), channel
    channel.shutdown()


@pytest.mark.parametrize("released_by", ["memory", "another unit"])
def test_a_release_between_load_and_separation_costs_nothing(healthy, monkeypatch, released_by):
    """The channel is free there, and the model it had loaded went with the worker."""
    prep, channel = healthy
    stream, gaps = channel.stream, []

    def stream_after_a_release(cmd, **kwargs):
        if not gaps:
            gaps.append(channel.generation())
            isolated.release_idle() if released_by == "memory" else channel.recycle(gaps[0])
        return stream(cmd, **kwargs)

    monkeypatch.setattr(channel, "stream", stream_after_a_release)
    assert prep.preprocess_audio("/tmp/film.wav") == "/tmp/film.wav.vocals.wav"
    assert channel.generation() == (0 if released_by == "memory" else 1)


def test_a_paused_separation_keeps_its_worker(healthy, monkeypatch):
    """The worker holds what the separation has finished."""
    prep, channel = healthy
    channel.call("configure", chunks=8, delay=0.2)
    pauses = iter([True])
    monkeypatch.setattr(resumable_decode, "preemption_pending", lambda: next(pauses, False))
    waited = []

    def wait_for_the_priority_task():
        isolated.release_idle()
        waited.append(channel.is_running())

    monkeypatch.setattr(isolated, "_yield_if_allowed", lambda _event, yield_cb: yield_cb())
    resumable_decode.separate(prep, "/tmp/film.wav", force=True, stage="LD Prep", preemption_check=wait_for_the_priority_task)
    assert waited == [True]
    isolated.release_idle()
    assert not channel.is_running(), "and gives it back once it is done"


def test_a_paused_separation_starts_over_when_its_worker_was_replaced(healthy, monkeypatch):
    """Another request's device fault retires the process that held the finished steps."""
    prep, channel = healthy
    channel.call("configure", chunks=8, delay=0.2)
    pauses = iter([True])
    monkeypatch.setattr(resumable_decode, "preemption_pending", lambda: next(pauses, False))
    monkeypatch.setattr(isolated, "_yield_if_allowed", lambda _event, yield_cb: yield_cb())
    replaced = []

    def another_request_hits_a_fault():
        replaced.append(channel.generation())
        channel.recycle(replaced[0])

    vocals = resumable_decode.separate(prep, "/tmp/film.wav", force=True, stage="LD Prep", preemption_check=another_request_hits_a_fault)
    assert vocals == "/tmp/film.wav.vocals.wav"
    assert channel.generation() == replaced[0] + 1


def test_a_released_model_is_no_longer_reported_as_loaded(healthy):
    """The dashboard reads it as memory in use."""
    prep, _channel = healthy
    prep.preprocess_audio("/tmp/film.wav")
    assert prep.separator is not None
    isolated.release_idle()
    assert prep.separator is None
