"""Worker diagnostics retained across command failures and abandoned streams."""

import os
from multiprocessing.connection import Connection

import pytest

from modules.inference.engines import worker_channel, worker_runtime


def _fail_load(depth: int) -> None:
    if depth:
        _fail_load(depth - 1)
    raise ValueError("private.wav")


def _serve(conn: Connection) -> None:
    worker_runtime.serve(conn, {"load_model": _fail_load}, {})


def _stream_then_echo(conn: Connection) -> None:
    """Queue replies deterministically, regardless of when the cancel reaches the pipe."""
    for request in worker_runtime.iter_requests(conn):
        if request.get("cmd") == "start":
            conn.send({"event": "tick"})
            conn.send({"event": "tick", "_handled": {"uvr.load": ("OSError", 7)}})
            conn.send({"event": "done", "_handled": {"uvr.cpu_retry": ("RuntimeError", 8)}})
        elif request.get("cmd") == "echo":
            conn.send({"ok": True, "result": os.getpid()})


def test_drain_collects_intermediate_and_terminal_diagnostics(monkeypatch: pytest.MonkeyPatch) -> None:
    """Closing after one tick delivers both discarded messages only outside the lock."""
    channel = worker_channel.WorkerChannel(_stream_then_echo, name="test-drain", log_tag="test", call_timeout_sec=5)
    deliveries = []

    def collect(batch: dict) -> None:
        if batch:
            deliveries.append((channel._lock.locked(), batch))

    monkeypatch.setattr(worker_channel.handled, "deliver", collect)
    try:
        pid = channel.call("echo")
        stream = channel.stream("start")
        assert next(stream) == {"event": "tick"}
        stream.close()
        assert deliveries == [(False, {"uvr.load": ("OSError", 7), "uvr.cpu_retry": ("RuntimeError", 8)})]
        assert channel.call("echo") == pid
    finally:
        channel.shutdown()


def test_isolated_load_keeps_bounded_locations_off_the_dashboard() -> None:
    """Traceback notes survive IPC while the dashboard's error string stays unchanged."""
    channel = worker_channel.WorkerChannel(_serve, name="test-load", log_tag="test", call_timeout_sec=5)
    try:
        with pytest.raises(worker_channel.WorkerReportedError) as caught:
            channel.call("load_model", depth=15)
        assert str(caught.value) == "ValueError: private.wav"
        (note,) = caught.value.__notes__
        _check_load_note(note)
    finally:
        channel.shutdown()


def _check_load_note(note: str) -> None:
    assert note.count("._fail_load:") == 8
    assert "private.wav" not in note
    assert "/" not in note
    assert "\\" not in note


@pytest.mark.parametrize("name", [None, "x" * 65, "path/to/module", "secret=token"])
def test_synthetic_frame_names_are_rejected(name: str | None) -> None:
    """Only bounded dotted identifiers can appear in the metadata."""
    assert worker_runtime._frame_name(name) == "anonymous"
