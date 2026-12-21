"""Cancellation must survive close errors without retrying or closing twice."""

import asyncio
import threading
from pathlib import Path
from unittest import mock

import pytest

from modules.api.support import request_utils


async def _cancel_during_read(path: Path) -> asyncio.Task:
    """Wait for the upload to own the handle before interrupting the reader."""
    reading = asyncio.Event()

    async def read(_size: int) -> bytes:
        reading.set()
        await asyncio.Event().wait()
        return b""

    upload = mock.Mock(seek=mock.AsyncMock(), read=read, file=mock.Mock())
    task = asyncio.create_task(request_utils._write_upload_to_disk(upload, str(path)))
    try:
        await asyncio.wait_for(reading.wait(), timeout=5)
    finally:
        task.cancel()
    return task


async def _check_discarded(task: asyncio.Task, target: Path) -> None:
    """A detached cleanup callback can finish after the cancellation reaches its caller."""
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, timeout=5)
    async with asyncio.timeout(5):
        while target.exists():
            await asyncio.sleep(0.01)


@pytest.mark.anyio
async def test_failed_close_does_not_replace_cancellation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A flush error during cancellation must never retry the upload synchronously."""
    target = tmp_path / "partial.wav"
    target.write_bytes(b"partial")
    handle = mock.Mock()
    handle.close.side_effect = OSError("flush failed")
    fallback = mock.Mock()
    monkeypatch.setattr(request_utils, "open", mock.Mock(return_value=handle), raising=False)
    monkeypatch.setattr(request_utils, "_write_upload_to_disk_sync_fallback", fallback)
    await _check_discarded(await _cancel_during_read(target), target)
    fallback.assert_not_called()
    handle.close.assert_called_once_with()


def _check_single_worker_close(callers: list[int], loop_thread: int) -> None:
    assert len(callers) == 1
    assert loop_thread not in callers


@pytest.mark.anyio
@pytest.mark.parametrize("cancel_read", [True, False])
async def test_second_cancel_during_close_never_reenters_close(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cancel_read: bool) -> None:
    """A second cancellation must not close the handle again on the event loop."""
    target = tmp_path / "partial.wav"
    target.write_bytes(b"partial")
    entered, release = threading.Event(), threading.Event()
    loop_thread = threading.get_ident()
    callers = []

    def close() -> None:
        callers.append(threading.get_ident())
        entered.set()
        if callers[-1] != loop_thread:
            release.wait(5)

    monkeypatch.setattr(request_utils, "open", mock.Mock(return_value=mock.Mock(close=close)), raising=False)
    if cancel_read:
        task = await _cancel_during_read(target)
    else:
        upload = mock.Mock(seek=mock.AsyncMock(), read=mock.AsyncMock(return_value=b""))
        task = asyncio.create_task(request_utils._write_upload_to_disk(upload, str(target)))
    try:
        assert await asyncio.to_thread(entered.wait, 5)
        task.cancel()
        # Give both the cancelled waiter and any open-task callback a turn.
        await asyncio.sleep(0)
        task.cancel()
        await asyncio.sleep(0)
        assert target.exists(), "unlink raced the blocked close"
    finally:
        release.set()
    await _check_discarded(task, target)
    _check_single_worker_close(callers, loop_thread)
