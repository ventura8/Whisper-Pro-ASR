"""Bound shutdown for the optional logtail-python 0.5.5 transport."""

from logtail import LogtailHandler as SDKHandler
from logtail.flusher import FlushWorker


class LogtailHandler(SDKHandler):
    """Keep the SDK queue and retry policy without holding the interpreter open."""

    def ensure_flush_thread_alive(self) -> None:
        # Python joins non-daemon threads before logging.shutdown runs. A failed
        # upload can otherwise sleep through the SDK retry schedule (1, 10, 60s).
        if self.flush_thread and self.flush_thread.is_alive():
            return
        worker = FlushWorker(self.uploader, self.pipe, self.buffer_capacity, self.flush_interval, self.check_interval)
        worker.daemon = True
        self.flush_thread = worker
        worker.start()

    def close(self) -> None:
        # logging.shutdown already called the SDK's bounded flush. Never join a
        # worker sleeping in backoff or wait again on a second shutdown call.
        worker = self.flush_thread
        self.flush_thread = None
        if worker is not None:
            worker.should_run = False
        super().close()
