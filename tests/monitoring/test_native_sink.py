"""Worker diagnostics must survive stalled or unavailable local logging."""

import io
import threading
from unittest.mock import Mock

import pytest

from modules.inference.engines import native_diagnostics as native


def test_stalled_local_writer_does_not_hold_worker_socket(monkeypatch: pytest.MonkeyPatch) -> None:
    """Multiple worker generations can finish while one shared stderr write is blocked."""
    blocked = threading.Event()
    release = threading.Event()
    drained = threading.Event()
    readers = []

    def stall(block: bytes) -> None:
        if block == b"first":
            blocked.set()
            release.wait(5)
        if block == b"last":
            drained.set()

    monkeypatch.setattr(native, "_emit_local", stall)
    sink = native._LOCAL
    try:
        sink.offer(b"first")
        assert blocked.wait(2)
        writer = sink._writer
        for _ in range(2):
            observer = native.NativeDiagnostics()
            source, output = native.socket.socketpair()
            with output:
                reader = threading.Thread(target=observer._drain, args=(source,), daemon=True)
                readers.append(reader)
                reader.start()
                output.sendall(b"CUDA out of memory")
            reader.join(2)
            assert source.fileno() == -1
            assert observer.reason == "CUDA out of memory"
        for _ in range(sink._blocks.maxsize - sink._blocks.qsize() - 1):
            sink.offer(b"backpressure")
        sink.offer(b"last")
        sink.offer(b"dropped")
        assert sink._writer is writer
        assert sink._blocks.qsize() == sink._blocks.maxsize
    finally:
        release.set()
        for reader in readers:
            reader.join(2)
    assert drained.wait(2)


def test_native_output_is_forwarded_to_stderr_only(monkeypatch: pytest.MonkeyPatch) -> None:
    """Local forwarding preserves partial lines even when native bytes are invalid."""
    local = io.StringIO()
    monkeypatch.setattr(native.sys, "stderr", local)
    native._emit_local(b"partial\xff")
    assert local.getvalue() == "partial\ufffd"


def test_unavailable_sink_never_queues_raw_output(monkeypatch: pytest.MonkeyPatch) -> None:
    """An unavailable writer must not retain raw output for a later generation."""
    sink = native._LocalForwarder()
    monkeypatch.setattr(threading.Thread, "start", Mock(side_effect=RuntimeError("unavailable")))
    sink.offer(b"drop")
    assert sink._blocks.empty()
