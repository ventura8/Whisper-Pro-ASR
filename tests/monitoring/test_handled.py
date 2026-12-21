"""Cross-process delivery, privacy, failure isolation and bounded duplicate suppression."""

import socket
from pathlib import Path
from unittest.mock import Mock

import pytest

from modules.inference.engines import native_diagnostics, worker_channel
from modules.inference.pipeline import vad
from modules.monitoring import error_reporting, handled, io_utils
from tests.inference.engines import worker_fixtures


@pytest.fixture(name="sdk")
def _sdk(monkeypatch: pytest.MonkeyPatch) -> Mock:
    client = Mock()
    monkeypatch.setitem(error_reporting._STATE, "sdk", client)
    monkeypatch.setattr(handled, "_LAST", {})
    return client


def test_native_abort_and_fallback(sdk: Mock) -> None:
    """Exercise fd 2 and a real spawn child, followed by a fresh RPC on a new generation."""
    channel = worker_channel.WorkerChannel(worker_fixtures.worker_main, name="faster_whisper-worker", log_tag="ASR", call_timeout_sec=15)
    try:
        with pytest.raises(worker_channel.WorkerAborted, match="CUDA unknown error") as caught:
            channel.call("abort")
        assert "private.wav" not in str(caught.value)
        assert not channel._native._reader.is_alive()
        assert channel.call("fallback") == "recovered"
        sdk.capture_event.assert_called_once()
        assert "uvr.cpu_retry" in str(sdk.capture_event.call_args)
        assert "private.wav" not in str(sdk.capture_event.call_args)
        assert channel._native.suffix() == ""
    finally:
        channel.shutdown()


def test_vad_failure_preserves_fallback(sdk: Mock, monkeypatch: pytest.MonkeyPatch) -> None:
    bad_vad = Mock(side_effect=RuntimeError("secret"))
    monkeypatch.setattr(vad, "lazy_import_vad", lambda: (bad_vad, Mock(), None))
    sdk.capture_event.side_effect = ValueError("unavailable")
    assert vad.get_speech_timestamps([]) == []
    event = sdk.capture_event.call_args.args[0]
    assert event["tags"]["fallback_stage"] == "vad.analysis"
    assert int(event["tags"]["catch_line"]) > 0
    assert "secret" not in str(event)


def test_opt_out_and_rate_limit(sdk: Mock, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(error_reporting._STATE, "sdk", None)
    handled.record("engine.unload", RuntimeError())
    error_reporting.capture_handled({})
    assert not handled._LAST
    monkeypatch.setitem(error_reporting._STATE, "sdk", sdk)
    monkeypatch.setattr(handled.time, "monotonic", Mock(side_effect=[10, 11, 311]))
    handled.record("invalid", KeyError())
    for _ in range(3):
        handled.record("engine.unload", RuntimeError())
    assert sdk.capture_event.call_count == 2


def test_worker_buffer_is_bounded_and_reset(sdk: Mock) -> None:
    with handled.worker_scope():
        handled.record("uvr.disk_full", OSError())
        handled.record("uvr.disk_full", OSError())
        assert handled.take_pending() == {"uvr.disk_full": ("OSError", 0)}
        handled.record("uvr.load", ValueError())
    assert not handled.take_pending()
    sdk.capture_event.assert_not_called()


def test_missing_storage_is_normal_but_invalid_data_is_reported(tmp_path: Path, sdk: Mock) -> None:
    path = tmp_path / "private.json"
    assert io_utils.load_json_list_file(str(path)) is None
    sdk.capture_event.assert_not_called()
    path.write_bytes(b"\xff")
    assert io_utils.load_json_list_file(str(path)) is None
    assert "UnicodeDecodeError" in str(sdk.capture_event.call_args)
    assert "private" not in str(sdk.capture_event.call_args)
    handled.record("uvr.load", type("Failureé", (Exception,), {})())
    assert "Failureé" not in str(sdk.capture_event.call_args)


def test_unknown_exception_name_and_capacity(sdk: Mock) -> None:
    handled.record("uvr.load", type("private.wav", (Exception,), {})())
    assert "private" not in str(sdk.capture_event.call_args)
    for index in range(130):
        handled.record("uvr.load", type(f"Failure{index}", (Exception,), {})())
    assert len(handled._LAST) == 128


def test_native_observer_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    observer = native_diagnostics.NativeDiagnostics()
    monkeypatch.setattr(native_diagnostics.socket, "socketpair", Mock(side_effect=OSError()))
    assert observer.start(Mock(), Mock(), Mock(), "test") is None
    assert observer.finish() == ""


def test_unknown_native_text_is_never_returned() -> None:
    assert native_diagnostics.classify(b"token=secret") == ""
    assert native_diagnostics.classify(b"secret CUBLAS_STATUS_EXECUTION_FAILED") == "cuBLAS execution failed"


def test_native_redirect_failure_still_runs_worker(monkeypatch: pytest.MonkeyPatch) -> None:
    main, conn = Mock(), Mock()
    monkeypatch.setattr(native_diagnostics, "os", Mock(dup2=Mock(side_effect=OSError())))
    source, output = socket.socketpair()
    with source, output:
        native_diagnostics._entry(main, conn, output)
    main.assert_called_once_with(conn)


def test_reader_start_failure_keeps_original_stderr(monkeypatch: pytest.MonkeyPatch) -> None:
    observer = native_diagnostics.NativeDiagnostics()
    monkeypatch.setattr(native_diagnostics.threading.Thread, "start", Mock(side_effect=RuntimeError()))
    assert observer.start(Mock(), Mock(), Mock(), "test") is None
    assert observer.finish() == ""


def test_reader_handles_delayed_and_fragmented_output() -> None:
    observer = native_diagnostics.NativeDiagnostics()
    source = Mock()
    source.recv.side_effect = [socket.timeout(), b"CUDA failed ", b"with error ", b"out of memory", b""]
    source.__enter__ = Mock()
    source.__exit__ = Mock(return_value=False)
    observer._drain(source)
    assert observer.suffix() == " (CUDA out of memory)"
