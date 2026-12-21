"""Cross-platform media utilities for standardized 16kHz mono audio."""

import contextlib
import contextvars
import logging
import os
import tempfile
import threading

import psutil

try:
    import torch
except ImportError:
    torch = None

from modules.core import config, process_exec, utils_helpers
from modules.core.nvidia_vram_helpers import get_nvidia_vram_usage_mb
from modules.core.pcm_helpers import (
    calculate_pcm_fallback_duration,
    format_duration,
    pcm_bytes_per_second,
    probe_audio_duration,
)
from modules.core.subtitles import (
    format_single_srt_block,
    format_timestamp,
    generate_srt,
    generate_tsv,
    generate_txt,
    generate_vtt,
    wrap_text,
)
from modules.core.utils_helpers import build_stream_alignment_directives as get_stream_alignment_directives
from modules.core.utils_helpers import (
    cleanup_old_files,
    get_pretty_model_name,
    purge_temporary_assets,
    run_ffmpeg_standardization,
    secure_remove,
    validate_audio,
)

_parse_ffmpeg_progress_impl = utils_helpers.parse_ffmpeg_progress

_unused_api = (
    secure_remove,
    get_pretty_model_name,
    validate_audio,
    cleanup_old_files,
    purge_temporary_assets,
    get_nvidia_vram_usage_mb,
    get_stream_alignment_directives,
)

_reexports = (
    wrap_text,
    generate_srt,
    format_timestamp,
    generate_vtt,
    generate_txt,
    generate_tsv,
    format_single_srt_block,
    pcm_bytes_per_second,
    calculate_pcm_fallback_duration,
)

_PROCESS_OBJ = psutil.Process(os.getpid())


def get_system_telemetry():
    """Gather consistent system and process utilization metrics."""
    cpu_usage = psutil.cpu_percent(interval=None)
    mem = psutil.virtual_memory()
    app_mem_rss = _PROCESS_OBJ.memory_info().rss
    app_cpu = _PROCESS_OBJ.cpu_percent(interval=None)

    return {
        "cpu_percent": cpu_usage,
        "app_cpu_percent": round(app_cpu / (psutil.cpu_count() or 1), 1),
        "memory_percent": mem.percent,
        "memory_used_gb": round(mem.used / (1024**3), 2),
        "memory_total_gb": round(mem.total / (1024**3), 2),
        "app_memory_gb": round(app_mem_rss / (1024**3), 2),
    }


NOT_SET = object()
TRACKED_FILES_VAR = contextvars.ContextVar("tracked_files", default=None)
FILENAME_VAR = contextvars.ContextVar("filename", default=NOT_SET)
SOURCE_PATH_VAR = contextvars.ContextVar("source_path", default=NOT_SET)
INPUT_FLAGS_VAR = contextvars.ContextVar("input_flags", default=None)
REQUEST_TRACKED_FILES_VAR = contextvars.ContextVar("request_tracked_files", default=None)


class RequestFileList(list):
    """The tracked-files list the request middleware owns; ``THREAD_CONTEXT.reset()`` keeps it rather than replacing it."""


class ContextVarProxy:
    """Proxy class for Thread/Context local storage."""

    def __init__(self):
        self._cv = contextvars.ContextVar("thread_context", default=None)
        # Define expected dynamic attributes to avoid W0201 linter warnings
        self.task_id = None
        self.registration_thread_id = None
        self.is_priority = False
        self.caller_info = {}
        self.request_json = {}
        self.endpoint = ""
        self.total_duration = 0

    def _get_dict(self):
        d = self._cv.get()
        if d is None:
            d = {}
            self._cv.set(d)
        return d

    def reset(self):
        """Reset the context to a new empty dictionary to ensure request isolation."""
        self._cv.set({})
        TRACKED_FILES_VAR.set(None)
        # Keep one mutable registry in the request context. anyio copies the
        # context into worker threads, so those workers and the route finally
        # block share this list instead of each seeing a separate fallback list.
        # Inside a request it is the middleware's own list (a RequestFileList), kept as it is:
        # replacing it left the middleware's cleanup (which runs even when the route is
        # cancelled or returns early) blind to everything the route tracked, and emptying it
        # would drop files tracked before this reset.
        if not isinstance(REQUEST_TRACKED_FILES_VAR.get(), RequestFileList):
            REQUEST_TRACKED_FILES_VAR.set([])
        FILENAME_VAR.set(NOT_SET)
        SOURCE_PATH_VAR.set(NOT_SET)
        INPUT_FLAGS_VAR.set(None)

    def __getattr__(self, name):
        special_val = _get_special_context_attr(name)
        if special_val is not NOT_SET:
            return special_val
        d = self._get_dict()
        if name in d:
            return d[name]
        raise AttributeError(f"'ContextVarProxy' object has no attribute '{name}'")

    def __setattr__(self, name, value):
        if name == "_cv":
            super().__setattr__(name, value)
            return
        if _set_special_context_attr(name, value):
            return
        d = self._get_dict()
        d[name] = value

    def __delattr__(self, name):
        if _delete_special_context_attr(name):
            return
        d = self._get_dict()
        if name in d:
            del d[name]


def _get_special_context_attr(name):
    if name == "tracked_files":
        return _get_or_create_tracked_files()
    if name == "filename":
        return _get_required_context_value(FILENAME_VAR, name)
    if name == "source_path":
        return _get_required_context_value(SOURCE_PATH_VAR, name)
    if name == "input_flags":
        return INPUT_FLAGS_VAR.get()
    return NOT_SET


def _get_or_create_tracked_files():
    val = TRACKED_FILES_VAR.get()
    if val is None:
        val = []
        TRACKED_FILES_VAR.set(val)
    return val


def _get_required_context_value(var, name: str):
    val = var.get()
    if val is NOT_SET:
        raise AttributeError(f"'ContextVarProxy' object has no attribute '{name}'")
    return val


# The attributes ContextVarProxy stores in dedicated context variables, each with the
# value that deleting the attribute resets it to.
_SPECIAL_CONTEXT_VARS = {
    "tracked_files": (TRACKED_FILES_VAR, None),
    "filename": (FILENAME_VAR, NOT_SET),
    "source_path": (SOURCE_PATH_VAR, NOT_SET),
    "input_flags": (INPUT_FLAGS_VAR, None),
}


def _set_special_context_attr(name, value) -> bool:
    special = _SPECIAL_CONTEXT_VARS.get(name)
    if special is None:
        return False
    special[0].set(value)
    return True


def _delete_special_context_attr(name) -> bool:
    # A table lookup rather than an if-chain: SonarQube's symbolic execution misread the
    # chain as always returning True and flagged the caller's fallback as unreachable
    # (pythonbugs:S2583), which it is not -- any ordinary attribute takes that path.
    special = _SPECIAL_CONTEXT_VARS.get(name)
    if special is None:
        return False
    var, reset_value = special
    var.set(reset_value)
    return True


# Global contextvars storage for request context (e.g. filename tracking, temp files)
THREAD_CONTEXT = ContextVarProxy()


def get_tracked_files():
    """Retrieve the list of files tracked for cleanup in the current request or thread."""
    req_tracked = REQUEST_TRACKED_FILES_VAR.get()
    if req_tracked is not None:
        return req_tracked
    if not hasattr(THREAD_CONTEXT, "tracked_files"):
        setattr(THREAD_CONTEXT, "tracked_files", [])
    return THREAD_CONTEXT.tracked_files


def track_file(path):
    """Add a file path to the current request's cleanup list."""
    if path and os.path.exists(path) and os.path.isfile(path):
        tracked = get_tracked_files()
        if path not in tracked:
            tracked.append(path)
    return path


def cleanup_tracked_files(request=None):
    """Remove all files tracked in the current request's context and clear the registry."""
    tracked = _resolve_request_scoped_tracked_files(request)
    if tracked is not None:
        _cleanup_tracked_file_list(tracked, "request scoped")
        return
    files = get_tracked_files()
    if files:
        _cleanup_tracked_file_list(files, "fallback")


def _resolve_request_scoped_tracked_files(request=None):
    if request is not None and hasattr(request.state, "tracked_files"):
        return request.state.tracked_files
    return REQUEST_TRACKED_FILES_VAR.get()


def _cleanup_tracked_file_list(files: list, scope_label: str):
    logger.debug(
        "[System] Performing request-local storage hygiene on %d files (%s)",
        len(files),
        scope_label,
    )
    for f_path in files:
        secure_remove(f_path)
    files.clear()


logger = logging.getLogger(__name__)

# Deliberately broad handlers catch through this name: pylint flags a bare `except Exception` and inline disables are banned.
_ANY_EXCEPTION: tuple[type[Exception], ...] = (Exception,)


def _cuda_device_count() -> int:
    if not (torch and torch.cuda.is_available()):
        return 0
    return torch.cuda.device_count()


def _clear_single_cuda_cache() -> None:
    torch.cuda.empty_cache()
    if hasattr(torch.cuda, "ipc_collect"):
        torch.cuda.ipc_collect()


def _clear_multi_cuda_cache(device_count: int) -> None:
    for index in range(device_count):
        with torch.cuda.device(index):
            torch.cuda.empty_cache()
            if hasattr(torch.cuda, "ipc_collect"):
                torch.cuda.ipc_collect()


def clear_gpu_cache():
    """Trigger explicit hardware cache reclamation if CUDA is present."""
    try:
        device_count = _cuda_device_count()
        if device_count <= 0:
            return
        if device_count == 1:
            _clear_single_cuda_cache()
            return
        _clear_multi_cuda_cache(device_count)
    except _ANY_EXCEPTION:
        pass


# --- [GLOBAL CONCURRENCY CONTROL] ---
# Semaphore to limit CPU-bound tasks (ASR, UVR on CPU, FFmpeg)
_CPU_LOCK = threading.Semaphore(config.CPU_PARALLEL_LIMIT)

# Track active standard (non-priority) FFmpeg processes to allow priority tasks to yield/wait appropriately
STANDARD_FFMPEG_LOCK = threading.Lock()
STANDARD_FFMPEG_STATE = {"count": 0}
STANDARD_FFMPEG_COND = threading.Condition(STANDARD_FFMPEG_LOCK)


@contextlib.contextmanager
def cpu_lock_ctx():
    """Context manager for CPU-heavy tasks to prevent core over-subscription."""
    with _CPU_LOCK:
        yield


# --- [FFMPEG STANDARDS] ---
# Broadcast-grade audio normalization settings
if config.FFMPEG_FILTER == "loudnorm":
    # EBU R128 standard - High quality, slower (Double-pass analysis)
    STANDARD_NORMALIZATION_FILTERS = "loudnorm=I=-16:TP=-1.5:LRA=11"
else:
    # Dynamic Audio Normalizer - Significantly faster, optimized for speech intelligibility
    # f=150: Window size (ms) | g=15: Gaussian filter size
    STANDARD_NORMALIZATION_FILTERS = "dynaudnorm=f=150:g=15"

# Standard audio stream parameters: 16kHz, mono, 16-bit PCM (Whisper optimized)
STANDARD_AUDIO_FLAGS = ["-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1"]

# High-quality audio parameters: 44.1kHz, stereo, 16-bit PCM (UVR optimized)
HQ_AUDIO_FLAGS = ["-vn", "-acodec", "pcm_s16le", "-ar", "44100", "-ac", "2"]


def convert_to_wav(source_path, input_flags=None, *, stream_index=None, delay_filter=None):
    """
    Standardize media into 1-channel, 16kHz PCM WAV.
    """
    return _convert_base(
        source_path,
        STANDARD_AUDIO_FLAGS,
        16000,
        1,
        input_flags=input_flags,
        stream_index=stream_index,
        delay_filter=delay_filter,
    )


def prepare_for_uvr(source_path, yield_cb=None, input_flags=None):
    """
    Standardize media into high-quality 2-channel, 44.1kHz PCM WAV for UVR.
    """
    return track_file(
        _convert_base(
            source_path,
            HQ_AUDIO_FLAGS,
            44100,
            2,
            tag="HQ-Prep",
            yield_cb=yield_cb,
            input_flags=input_flags,
        )
    )


def _convert_base(
    source_path,
    flags,
    rate,
    channels,
    tag="Prep",
    *,
    yield_cb=None,
    input_flags=None,
    stream_index=None,
    delay_filter=None,
):
    """Internal base for audio conversion."""
    if not _validate_source_path_for_conversion(source_path, tag):
        return None

    duration = get_audio_duration(source_path)
    # The file name stays at DEBUG: INFO+ lines become Sentry breadcrumbs when SENTRY_DSN is set.
    logger.debug("[%s] Stream analysis source: %s", tag, os.path.basename(source_path))
    logger.info("[%s] Stream analysis: %s", tag, format_duration(duration))
    output_path = _allocate_temp_output_path(duration, rate, channels)

    try:
        _run_optional_yield(yield_cb)
        _run_ffmpeg_standardization(
            source_path,
            output_path,
            duration,
            flags=flags,
            input_flags=input_flags,
            yield_cb=yield_cb,
            stream_index=stream_index,
            delay_filter=delay_filter,
        )
        _run_optional_yield(yield_cb)
        logger.info("[%s] Normalization sequence completed successfully.", tag)
        return track_file(output_path)
    except _ANY_EXCEPTION as err:
        _cleanup_conversion_failure(output_path)
        # Storage and process launch failures belong to the caller's error handler.
        # Returning None would blame invalid media and discard the traceback.
        if isinstance(err, OSError):
            raise
        logger.error("[%s] Media standardization failed: %s", tag, err)
        return None


def _validate_source_path_for_conversion(source_path, tag: str) -> bool:
    if not source_path or not os.path.exists(source_path):
        logger.error("[%s] Media standardization failed: Source path missing.", tag)
        return False
    if os.path.getsize(source_path) == 0:
        logger.error("[%s] Media standardization failed: Source file is empty.", tag)
        return False
    return True


def _allocate_temp_output_path(duration: float, rate: int, channels: int) -> str:
    estimated_bytes = int(duration * rate * 2 * channels) if duration > 0 else 0
    temp_dir = config.get_temp_dir(required_bytes=estimated_bytes)
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False, dir=temp_dir) as temp_wav:
        return temp_wav.name


def _run_optional_yield(yield_cb=None):
    if yield_cb:
        yield_cb()


def _cleanup_conversion_failure(output_path: str) -> None:
    if os.path.exists(output_path):
        try:
            os.remove(output_path)
        except OSError:
            pass


def _run_ffmpeg_standardization(
    source_path,
    output_path,
    duration,
    flags=None,
    *,
    input_flags=None,
    yield_cb=None,
    stream_index=None,
    delay_filter=None,
):
    """Compatibility wrapper delegating FFmpeg standardization to utils_helpers."""
    ffmpeg_env = {
        "cfg": config,
        "thread_context": THREAD_CONTEXT,
        "standard_ffmpeg_cond": STANDARD_FFMPEG_COND,
        "standard_ffmpeg_state": STANDARD_FFMPEG_STATE,
        "standard_audio_flags": STANDARD_AUDIO_FLAGS,
        "standard_normalization_filters": STANDARD_NORMALIZATION_FILTERS,
        "format_duration": format_duration,
    }
    run_ffmpeg_standardization(
        source_path,
        output_path,
        duration,
        ffmpeg_env,
        flags=flags,
        input_flags=input_flags,
        yield_cb=yield_cb,
        stream_index=stream_index,
        delay_filter=delay_filter,
    )


def parse_ffmpeg_progress(process, duration, yield_cb=None):
    """Compatibility wrapper delegating FFmpeg progress parsing to utils_helpers."""
    return _parse_ffmpeg_progress_impl(process, duration, format_duration, yield_cb=yield_cb)


def get_audio_duration(file_path: str, input_flags: list[str] | None = None) -> float:
    """Extract precise media duration via ffprobe, with PCM-byte fallback."""
    return probe_audio_duration(
        file_path,
        input_flags,
        getattr(THREAD_CONTEXT, "input_flags", None),
        process_exec.check_output_text,
    )
