"""Give an engine whose worker or device failed another chance, a bounded number of times.

Four failures used to cost the whole job, though the work itself was fine: the kernel killing
the worker for memory, a call that hung until its deadline, a graphics card with no memory left,
and an Intel GPU whose context broke (``CL_OUT_OF_RESOURCES``). The last also failed every job after it, because the worker
stayed up with the broken context. A new process starts with a clean one.

The ladder is short on purpose: one attempt on a fresh worker, then -- with an engine that
can also run on the CPU -- one there. It covers loading the model as well as using it. After that the failure is the caller's.
"""

from __future__ import annotations

import importlib
import logging
from collections.abc import Callable
from typing import Any

from modules.inference.engines.worker_errors import WorkerDied, failure_facts, faulty_generation, fresh_worker_may_help, is_out_of_memory
from modules.monitoring import handled

logger = logging.getLogger(__name__)


def recovery_for(engine: Any) -> Callable[[Exception], bool]:
    """The attempts left for one request on ``engine``.

    The returned function is given each failure. It readies the engine for another attempt, or
    answers False when the failure should reach the caller.
    """
    steps = iter((_on_fresh_worker, _on_cpu))

    def recover(error: Exception) -> bool:
        if not _is_isolated(engine) or not fresh_worker_may_help(error):
            return False
        return next(steps, _give_up)(engine, error)

    return recover


def _on_fresh_worker(engine: Any, error: Exception) -> bool:
    handled.record("engine.worker_retry", error, failure_facts(error))
    logger.warning("[Isolated] %s failed (%s); retrying on a fresh worker.", engine.engine_type, _brief(error))
    if isinstance(error, WorkerDied) or is_out_of_memory(error):
        _release_idle_separators()
    engine.restart(failed=faulty_generation(error))
    return True


def _on_cpu(engine: Any, error: Exception) -> bool:
    if not engine.can_move_to_cpu():
        return False
    handled.record("engine.cpu_retry", error, failure_facts(error))
    logger.warning(
        "[Isolated] %s failed again on %s (%s); continuing on the CPU until the model is next unloaded.",
        engine.engine_type,
        engine.unit["id"],
        _brief(error),
    )
    engine.restart(failed=faulty_generation(error), on_cpu=True)
    return True


def _give_up(_engine: Any, _error: Exception) -> bool:
    return False


def _is_isolated(engine: Any) -> bool:
    """Read off the type: a MagicMock would answer yes to any attribute asked of an instance."""
    return getattr(type(engine), "IS_ISOLATED_ENGINE", False) is True


def _brief(error: Exception) -> str:
    return str(error).replace("\n", " ")[:200]


def _release_idle_separators() -> None:
    """Free the vocal separation model before the retry: it shares the card, and memory is also why the kernel kills a worker.

    Resolved at call time, because the preprocessing package imports the engines package.
    """
    importlib.import_module("modules.inference.pipeline.preprocessing.isolated").release_idle()
