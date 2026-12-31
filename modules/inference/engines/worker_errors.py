"""How an isolated worker's failure is told to its caller, and which failures a fresh worker can cure."""

from __future__ import annotations

import re


class WorkerError(RuntimeError):
    """Raised when an isolated worker reports a failure, dies, or times out."""

    #: The generation of the worker that reported the failure; None when that worker is already gone.
    generation: int | None = None


class WorkerAborted(WorkerError):
    """The native runtime terminated the worker with SIGABRT."""


class WorkerDied(WorkerError):
    """The worker process ended during a call: killed by the kernel, or a native crash."""


class WorkerTimedOut(WorkerError):
    """The worker said nothing for a whole deadline and was terminated."""


class WorkerReportedError(WorkerError):
    """Raised when the worker itself reported a handler error, rather than dying.

    Separated from its base so a caller can retry a *dead* worker -- respawning is often
    enough -- without also retrying a failure the worker was healthy enough to describe.
    Retrying the latter just runs the same failing work twice.
    """


def reported_error_for(error_cls: type[WorkerError]) -> type[WorkerError]:
    """Return the reported-error subclass matching ``error_cls``.

    A caller that passes its own error type still gets a distinguishable reported variant,
    so ``except <their type>`` keeps working while ``except WorkerReportedError`` narrows.
    """
    if error_cls is WorkerError:
        return WorkerReportedError
    if issubclass(error_cls, WorkerReportedError):
        return error_cls
    return type(f"{error_cls.__name__}Reported", (WorkerReportedError, error_cls), {})


def narrowed(error_cls: type[WorkerError], kind: type[WorkerError]) -> type[WorkerError]:
    """``kind`` on a channel using the common error type; a channel with its own type keeps raising that."""
    return kind if error_cls is WorkerError else error_cls


#: What the Intel GPU and NPU drivers say when the *device context* failed rather than the
#: work. OpenVINO warns that later calls on such a context may fail or hang, so the process
#: holding it has to go; the same work usually succeeds in a new one. Matched as text because
#: the runtimes raise these as RuntimeError, as ONNX Runtime's own ``Fail``, and -- once they
#: have crossed the pipe -- as WorkerReportedError.
_DEVICE_FAULTS = (
    "CL_OUT_OF_RESOURCES",
    "CL_OUT_OF_HOST_MEMORY",
    "CL_MEM_OBJECT_ALLOCATION_FAILURE",
    "CL_DEVICE_NOT_AVAILABLE",
    "CL_INVALID_COMMAND_QUEUE",
    "CL_EXEC_STATUS_ERROR_FOR_EVENTS_IN_WAIT_LIST",
    "ZE_RESULT_ERROR_DEVICE_LOST",
)

#: The card is full, usually of another program's work. Trying again helps only once something
#: was freed, and otherwise the CPU still can do the job.
_OUT_OF_MEMORY = ("CUDA failed with error out of memory", "CUDA out of memory")

#: The worker was replaced between a caller's load or generation check and its request.
_STALE_HANDLES = ("No engine loaded for handle", "No preprocessor loaded for handle")


def is_device_fault(error: BaseException) -> bool:
    """Whether ``error`` means the accelerator's context is broken, not that the request was bad."""
    text = str(error)
    return any(marker in text for marker in _DEVICE_FAULTS)


def is_out_of_memory(error: BaseException) -> bool:
    """Whether the graphics card had no memory left for the model or the work."""
    text = str(error)
    return any(marker in text for marker in _OUT_OF_MEMORY)


def _spoils_the_worker(error: BaseException) -> bool:
    """A broken context stays broken, and a full card is given back whole only by ending the process."""
    return is_device_fault(error) or is_out_of_memory(error)


def faulty_generation(error: BaseException) -> int | None:
    """The generation to retire for ``error``: only a worker whose device context broke or filled up has to go.

    Taken from the failure, not from what the caller last loaded: the worker may have been
    replaced since, and then the replacement is the broken one.
    """
    return getattr(error, "generation", None) if _spoils_the_worker(error) else None


#: What the channel's own messages say about a worker that went silent or away.
_CHANNEL_FACTS = {
    "failed_command": re.compile(r"during '([a-z_]{1,40})'"),
    "silent_sec": re.compile(r"worker timed out after (\d[\d.e+-]{0,23})s during"),
    "killed_by_signal": re.compile(r"killed by signal (\d{1,3})"),
    "exit_code": re.compile(r"\(exit code (\d{1,3})\)"),
}


def _first_marker(error: BaseException) -> str:
    text = str(error)
    return next((marker for marker in (*_DEVICE_FAULTS, *_OUT_OF_MEMORY, *_STALE_HANDLES) if marker in text), "other")


def failure_facts(error: BaseException) -> dict[str, str]:
    """What failed, for an error report that must not carry the message itself.

    A message the worker reported can name files, so only the known phrase found in it is told.
    The other messages are the channel's own, and only fixed words and numbers are taken from them.
    """
    if isinstance(error, WorkerReportedError):
        return {"failure": _first_marker(error)}
    text = str(error)
    found = {name: pattern.search(text) for name, pattern in _CHANNEL_FACTS.items()}
    return {name: match[1] for name, match in found.items() if match}


def _is_stale_handle(error: BaseException) -> bool:
    text = str(error)
    return any(marker in text for marker in _STALE_HANDLES)


def fresh_worker_may_help(error: BaseException) -> bool:
    """Whether the same request is worth sending to a new worker.

    WorkerAborted is left out: the engine proxy already replays a CUDA abort once itself.
    """
    if isinstance(error, (WorkerDied, WorkerTimedOut)):
        return True
    return isinstance(error, WorkerReportedError) and (_spoils_the_worker(error) or _is_stale_handle(error))
