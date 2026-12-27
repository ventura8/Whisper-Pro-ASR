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
