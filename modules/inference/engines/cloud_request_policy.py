"""Whether the current request may use external cloud ASR providers.

Two switches force local-only execution even when a cloud engine (CLOUD-WHISPER & co.) is
configured, so audio never leaves the host:

* ``PRIVACY_MODE=true`` -- deployment-wide; every request runs locally.
* ``local_only=true`` on ``/asr`` or ``/detect-language`` -- per request. The route records it
  on ``utils.THREAD_CONTEXT.local_only``; an isolated engine worker cannot see the parent's
  thread context, so IsolatedEngine forwards the flag with each call and the worker applies it
  through :func:`scope`.

A cloud engine consults :func:`is_local_only` before trying any provider; when it is set the
cascade is skipped and the unit's local fallback engine serves the request.
"""

import contextlib
import contextvars
import os
import sys
from typing import Iterator

PRIVACY_MODE_ENV = "PRIVACY_MODE"
_TRUTHY = ("1", "true", "yes", "on")
_UTILS_MODULE = "modules.core.utils"

#: Request-scoped override (used inside isolated engine workers).
_LOCAL_ONLY: contextvars.ContextVar[bool] = contextvars.ContextVar("cloud_local_only", default=False)


def privacy_mode() -> bool:
    """Deployment-wide PRIVACY_MODE: never send audio to an external provider."""
    return os.getenv(PRIVACY_MODE_ENV, "").strip().lower() in _TRUTHY


def _thread_context_local_only() -> bool:
    # Looked up in sys.modules rather than imported: engine modules must not import the
    # request layer, and a worker process that never loaded it simply has no request flag.
    utils = sys.modules.get(_UTILS_MODULE)
    context = getattr(utils, "THREAD_CONTEXT", None)
    return bool(getattr(context, "local_only", False)) if context is not None else False


def is_local_only() -> bool:
    """True when the current request must not reach any cloud provider."""
    return privacy_mode() or _LOCAL_ONLY.get() or _thread_context_local_only()


@contextlib.contextmanager
def scope(local_only: bool) -> Iterator[None]:
    """Apply a per-request ``local_only`` flag for the duration of one engine call."""
    token = _LOCAL_ONLY.set(bool(local_only))
    try:
        yield
    finally:
        _LOCAL_ONLY.reset(token)
