"""Preserve local worker stderr while extracting a bounded, allowlisted native failure reason."""

import contextlib
import logging
import os
import queue
import socket
import sys
import threading
from collections.abc import Callable
from multiprocessing.connection import Connection
from typing import Any

logger = logging.getLogger(__name__)
_REASONS = {
    b"cuda failed with error unknown error": "CUDA unknown error",
    b"cuda error: an illegal memory access": "CUDA illegal memory access",
    b"cuda failed with error an illegal memory access": "CUDA illegal memory access",
    b"cuda failed with error out of memory": "CUDA out of memory",
    b"cuda out of memory": "CUDA out of memory",
    b"cublas_status_alloc_failed": "cuBLAS allocation failed",
    b"cublas_status_execution_failed": "cuBLAS execution failed",
    b"cudnn_status_execution_failed": "cuDNN execution failed",
    b"cuda error: device-side assert": "CUDA device assertion",
}


def classify(data: bytes) -> str:
    """Only fixed labels may leave the machine, even if a line contains credentials."""
    lowered = data.lower()
    return next((label for marker, label in _REASONS.items() if marker in lowered), "")


def _entry(main: Callable, conn: Connection, output: socket.socket) -> None:
    """Redirect fd 2 in the spawned child only, including writes from C++."""
    with output:
        try:
            # A stalled local log destination must never block inference. Under
            # backpressure native writes can be dropped, just like diagnostic data.
            output.setblocking(False)
            os.dup2(output.fileno(), 2)
        except OSError:
            logger.debug("Native diagnostic stream unavailable")
    main(conn)


def _emit_local(block: bytes) -> None:
    # A standalone handler bypasses root integrations. Raw native output must
    # stay on the original local stderr and never become a breadcrumb.
    local = logging.StreamHandler(sys.stderr)
    local.terminator = ""
    local.emit(logging.LogRecord("native", logging.INFO, "", 0, block.decode(errors="replace"), (), None))


class _LocalForwarder:
    """Share one bounded local sink across worker generations, even if stderr stalls."""

    def __init__(self) -> None:
        self._blocks: queue.Queue[bytes] = queue.Queue(maxsize=32)
        self._start_lock = threading.Lock()
        self._writer: threading.Thread | None = None

    def start(self) -> bool:
        """Start at most one writer and tolerate resource exhaustion during startup."""
        with self._start_lock:
            if self._writer is None or not self._writer.is_alive():
                self._writer = threading.Thread(target=self._write, daemon=True, name="native-log-sink")
                try:
                    self._writer.start()
                except RuntimeError:
                    return False
            return True

    def offer(self, block: bytes) -> None:
        """Drop local output under backpressure without interrupting classification."""
        # Never retain an observer or its socket in the writer.
        if not self.start():
            return
        with contextlib.suppress(queue.Full):
            self._blocks.put_nowait(block)

    def _write(self) -> None:
        while True:
            block = self._blocks.get()
            try:
                _emit_local(block)
            finally:
                self._blocks.task_done()
                del block


_LOCAL = _LocalForwarder()


class NativeDiagnostics:
    """Drain independently of the RPC lock, including the final writes before abort()."""

    def __init__(self) -> None:
        self.reason = ""
        self._stop = threading.Event()
        self._reader: threading.Thread | None = None

    def start(self, ctx: Any, main: Callable, conn: Connection, name: str) -> Any:
        """Fall back to inherited stderr if the optional observer cannot start."""
        if os.name != "posix":
            return None
        try:
            source, output = socket.socketpair()
        except OSError:
            return None
        with output:
            try:
                source.settimeout(0.25)
                self._reader = threading.Thread(target=self._drain, args=(source,), daemon=True, name="native-stderr")
                self._reader.start()
            except (OSError, RuntimeError):
                source.close()
                self._reader = None
                return None
            process = ctx.Process(target=_entry, args=(main, conn, output), daemon=True, name=name)
            process.start()
            return process

    def _drain(self, source: socket.socket) -> None:
        tail = b""
        with source, contextlib.suppress(OSError):
            while not self._stop.is_set():
                try:
                    block = source.recv(8192)
                except socket.timeout:
                    continue
                if not block:
                    return
                self.reason = classify(tail + block) or self.reason
                tail = (tail + block)[-96:]
                _LOCAL.offer(block)

    def suffix(self) -> str:
        """Only append a reason when the native runtime identified one."""
        return f" ({self.reason})" if self.reason else ""

    def finish(self) -> str:
        """Wait briefly for EOF. Descendants can retain stderr, so never wait indefinitely."""
        if self._reader is not None:
            self._reader.join(timeout=0.25)
            self._stop.set()
        return self.reason
