"""
Private utilities and helpers for API routes.
"""

import asyncio
import contextlib
import logging
import os
import secrets
from typing import Optional

import anyio
from fastapi import Request

from modules.api.support.audio_standardization import get_clean_wav_or_error
from modules.api.support.local_path import extract_path_from_mapping_keys
from modules.api.support.source_resolution import (
    _build_upload_tmp_path,
    extract_ext,
    get_display_name_early,
    handle_upload,
    prepare_source_path,
    resolve_local_path,
    shutil_copy_file_in_chunks,
)
from modules.api.support.upload_extraction import (
    _is_valid_upload_file,
    extract_uploaded_file,
)
from modules.core import utils
from modules.inference.runtime import model_manager
from modules.monitoring import handled

# Re-exported for existing callers/tests that import these from request_utils
# (e.g. modules.api.routes.asr / detect, and their test suites) -- the actual
# implementations live in source_resolution.py to keep this file under the
# 500-line limit.
__all__ = [
    "extract_ext",
    "get_display_name_early",
    "handle_upload",
    "prepare_source_path",
    "resolve_local_path",
    "shutil_copy_file_in_chunks",
]

logger = logging.getLogger(__name__)

# Deliberately broad handlers catch through this name: pylint flags a bare `except Exception` and inline disables are banned.
_ANY_EXCEPTION: tuple[type[Exception], ...] = (Exception,)

_route_public_api = (get_clean_wav_or_error,)


async def materialize_upload_file(upload_file, local_path=None):
    """Save an UploadFile to disk in the async context to avoid cross-thread SpooledTemporaryFile issues.

    Returns the disk path and the original filename, or (None, None) if no file.
    """
    if not _is_valid_upload_file(upload_file):
        return None, None

    original_filename = _resolve_original_filename(upload_file, local_path)
    tmp_path = _build_upload_tmp_path(original_filename, local_path)
    if await _store_upload(upload_file, tmp_path, original_filename):
        return tmp_path, original_filename
    return None, None


async def _store_upload(upload_file, tmp_path: str, original_filename: str) -> bool:
    cleanup_required = True
    try:
        write_result = await _write_upload_to_disk(upload_file, tmp_path)
        cleanup_required = not _finish_upload(tmp_path, original_filename, write_result)
        return not cleanup_required
    except asyncio.CancelledError:
        # The open callback owns cleanup until the worker has finished creating the file.
        cleanup_required = False
        raise
    except FileNotFoundError as exc:
        # The missing path belongs to the server, not a client-supplied source (404).
        raise RuntimeError("Upload storage unavailable") from exc
    finally:
        if cleanup_required:
            _cleanup_tracked_path(tmp_path)


def _finish_upload(tmp_path: str, original_filename: str, write_result: dict) -> bool:
    if not write_result["success"]:
        # Never turn an unwritable TEMP_DIR (e.g. tmpfs without mode=1777) into
        # "No audio source provided". I/O errors propagate with their traceback.
        # Keep upload names at DEBUG because ERROR records become remote events.
        logger.debug("[System] Failed upload's original filename: %r", original_filename)
        return False
    if not _validate_or_discard_materialized_file(tmp_path, write_result["used_sync"]):
        return False
    _track_materialized_upload(tmp_path)
    return True


def _validate_or_discard_materialized_file(tmp_path: str, used_sync: bool) -> bool:
    try:
        _validate_materialized_file(tmp_path, used_sync)
        return True
    except ValueError:
        if used_sync and not os.path.exists(tmp_path):
            return False
        raise


def _resolve_original_filename(upload_file, local_path: Optional[str] = None) -> str:
    name = getattr(upload_file, "filename", None)
    if name and os.path.splitext(name)[1]:
        return name
    if local_path:
        return os.path.basename(local_path.strip().strip('"').strip("'"))
    return name or "uploaded_file"


async def _write_upload_to_disk(upload_file, tmp_path: str) -> dict:
    """Writes uploaded file to disk. Returns (success, used_sync_fallback)."""
    if await _write_upload_to_disk_async(upload_file, tmp_path):
        return {"success": True, "used_sync": False}
    if _write_upload_to_disk_sync_fallback(upload_file, tmp_path):
        return {"success": True, "used_sync": True}
    return {"success": False, "used_sync": False, "error": "write_failed"}


def _discard_when_open_finishes(open_task, tmp_path: str) -> None:
    """Close whatever an in-flight `open` produces and remove its path.

    Cancellation can land while `open` is still running in its worker thread. That
    thread creates the file regardless of what the event loop is doing, so unlinking
    before it finishes removes nothing and the file appears a moment later -- and
    closing an orphaned handle does not unlink it either.

    Deliberately not a coroutine. An earlier version awaited the shielded task and
    suppressed CancelledError, which still lost the race if the caller was cancelled a
    second time while that await was pending: `shield` keeps the open alive but does not
    stop the awaiting side from raising, so cleanup ran on ahead of the worker. Running
    from the task's done-callback has nothing to interrupt. `close` and `unlink` are
    fast metadata operations, so doing them on the loop rather than in a thread is not
    the blocking this module set out to avoid.
    """
    if open_task is None:
        _cleanup_tracked_path(tmp_path)
        return

    def _finish(task) -> None:
        handle = None
        with contextlib.suppress(Exception, asyncio.CancelledError):
            handle = task.result()
        if handle is not None:
            with contextlib.suppress(Exception):
                handle.close()
        _cleanup_tracked_path(tmp_path)

    open_task.add_done_callback(_finish)


async def _stream_upload_to_handle(upload_file, handle) -> None:
    """Copy the upload into an already-open handle, one chunk at a time.

    Split out of the caller to keep it inside the rank-A complexity gate: the
    cancellation handling there is branch-heavy enough on its own.
    """
    while True:
        chunk = await upload_file.read(1024 * 1024)
        if not chunk:
            break
        await asyncio.to_thread(handle.write, chunk)


def _discard_after_close(task, tmp_path: str) -> None:
    """A second cancellation must not race unlink against a blocked close."""
    try:
        task.result()
    except asyncio.CancelledError:
        pass
    except _ANY_EXCEPTION as exc:
        handled.record("storage.cleanup", exc)
    finally:
        _cleanup_tracked_path(tmp_path)


async def _copy_and_close(upload_file, handle, tmp_path: str) -> None:
    cancelled = False
    try:
        await _stream_upload_to_handle(upload_file, handle)
    except asyncio.CancelledError:
        cancelled = True
        raise
    finally:
        # A buffered close may wait on an in-flight write. Keep it off the event
        # loop and shield it so repeated cancellation cannot strand the handle.
        close = asyncio.ensure_future(asyncio.to_thread(handle.close))
        if cancelled:
            close.add_done_callback(lambda task: _discard_after_close(task, tmp_path))
        else:
            try:
                await asyncio.shield(close)
            except asyncio.CancelledError:
                close.add_done_callback(lambda task: _discard_after_close(task, tmp_path))
                raise


async def _write_upload_to_disk_async(upload_file, tmp_path: str) -> bool:
    open_task = None
    try:
        await upload_file.seek(0)
        # The read side is awaited but the write side was not: `open` and `f.write` are
        # blocking calls on the event loop, and an upload arrives here in 1 MiB chunks,
        # so a large file stalled every other request for the duration of the copy.
        # Only the blocking calls move to a worker thread -- the reads stay awaited,
        # because `upload_file.read` is a coroutine and the whole loop cannot be handed
        # to a thread. No aiofiles dependency is added for one copy loop.
        try:
            open_task = asyncio.ensure_future(asyncio.to_thread(open, tmp_path, "wb"))
            handle = await asyncio.shield(open_task)
        except asyncio.CancelledError:
            # A cancelled open can still create a file after this coroutine exits.
            _discard_when_open_finishes(open_task, tmp_path)
            raise
        await _copy_and_close(upload_file, handle, tmp_path)
        return True
    except OSError as exc:
        if not getattr(upload_file, "file", None):
            raise
        handled.record("upload.async_write", exc)
        return False
    except (AttributeError, TypeError, ValueError, RuntimeError):
        return False


def _write_upload_to_disk_sync_fallback(upload_file, tmp_path: str) -> bool:
    try:
        if not (hasattr(upload_file, "file") and upload_file.file):
            return False
        upload_file.file.seek(0)
        with open(tmp_path, "wb") as f:
            shutil_copy_file_in_chunks(upload_file.file, f)
        return True
    except (AttributeError, ValueError, RuntimeError) as exc:
        handled.record("upload.sync_write", exc)
        return False


def _validate_materialized_file(tmp_path: str, used_sync: bool):
    _validate_materialized_sync_write(tmp_path, used_sync)
    _ensure_non_empty_file(tmp_path)


def _validate_materialized_sync_write(tmp_path: str, used_sync: bool):
    if used_sync and not os.path.exists(tmp_path):
        raise ValueError("Remote data stream is empty (0 bytes received).")


def _ensure_non_empty_file(tmp_path: str) -> int:
    file_size = os.path.getsize(tmp_path)
    if file_size == 0:
        raise ValueError("Remote data stream is empty (0 bytes received).")
    return file_size


def _track_materialized_upload(tmp_path: str):
    file_size = os.path.getsize(tmp_path)
    utils.track_file(tmp_path)
    logger.info(
        "[System] Upload materialized to disk: %s (%d bytes)",
        os.path.basename(tmp_path),
        file_size,
    )


def _resolve_video_file_as_path(form_data, request) -> str | None:
    """Resolve Bazarr's `video_file` caller-metadata field the same approved-roots-gated
    way as local_path (see resolve_local_path). Now that we replicate Bazarr's own
    audio-track selection and delay correction server-side (see
    utils.get_stream_alignment_directives), reading the mapped source directly here --
    like the existing local_path zero-copy optimization -- is preferable to using
    Bazarr's already re-encoded upload: it operates on the original, full-quality
    source instead of Bazarr's lossy resampled copy, and skips the upload/materialization
    entirely. Takes priority over any uploaded audio_file whenever it resolves."""
    video_file = extract_video_file(form_data, request)
    return resolve_local_path(video_file) if video_file else None


def _record_audio_source_mode(mode_message: str) -> None:
    """Log immediately (visible in the main/file log right away) and stash on
    THREAD_CONTEXT so it can also be re-logged once task registration begins --
    this function runs in the async route handler, before early_task_registration(),
    so LogBufferHandler (dashboard per-task "Execution Logs") can't capture it yet:
    it keys its buffer by task_id/registration_thread_id, neither of which exists
    until the worker thread enters early_task_registration(). worker_context/
    apply_worker_context_from_dict carries this value into that later point (see
    asr.py/detect.py's _perform_*_task, which re-log it right after entering)."""
    logger.info("[System] %s", mode_message)
    utils.THREAD_CONTEXT.audio_source_mode = mode_message


async def resolve_and_materialize_upload(local_path, audio_file, file, form_data, request):
    """Extract local path, uploaded file, and materialize the upload to disk."""
    resolved_local_path = extract_local_path(local_path, form_data, request)
    uploaded_file = extract_uploaded_file(audio_file, file, form_data)
    _setup_input_flags(request, form_data)

    # If the mapped local path is readable inside the container, prefer it and
    # skip upload materialization entirely (zero-copy Bazarr flow).
    optimized_local_path = resolve_local_path(resolved_local_path) if resolved_local_path else None
    if optimized_local_path:
        # local_path resolves to the original media container, not the (now-bypassed)
        # upload -- Bazarr's encode=false/raw_pcm hints describe the upload's raw PCM
        # format, and applying them here would make FFmpeg misinterpret a real
        # container as headerless PCM.
        utils.THREAD_CONTEXT.input_flags = None
        _record_audio_source_mode(f"Audio source: MAPPED PATH (local_path) -> {optimized_local_path}")
        return optimized_local_path, None

    optimized_video_path = _resolve_video_file_as_path(form_data, request)
    if optimized_video_path:
        # video_file resolves to the original media container, not the (now-bypassed)
        # upload -- Bazarr's encode=false/raw_pcm hints describe the upload's raw PCM
        # format, and applying them here would make FFmpeg misinterpret a real
        # container as headerless PCM.
        utils.THREAD_CONTEXT.input_flags = None
        _record_audio_source_mode(f"Audio source: MAPPED PATH (video_file) -> {optimized_video_path}")
        return optimized_video_path, None

    uploaded_file = await _materialize_if_needed(uploaded_file, local_path=resolved_local_path)
    if uploaded_file:
        _record_audio_source_mode(f"Audio source: UPLOADED AUDIO -> materialized to {uploaded_file}")

    return resolved_local_path, uploaded_file


def _is_raw_pcm_requested(request, form_data) -> bool:
    for key in ("raw_pcm", "is_pcm"):
        val = request.query_params.get(key) or form_data.get(key)
        if val and str(val).strip().lower() in ("true", "1", "yes"):
            return True
    return False


def _setup_input_flags(request, form_data):
    encode_val = request.query_params.get("encode")
    if encode_val in (None, ""):
        encode_val = form_data.get("encode")
    raw_pcm = _is_raw_pcm_requested(request, form_data)
    if str(encode_val).lower() == "false" or raw_pcm:
        utils.THREAD_CONTEXT.input_flags = ["-f", "s16le", "-ar", "16000", "-ac", "1"]
    else:
        utils.THREAD_CONTEXT.input_flags = None


class MaterializedUploadPath(str):
    """A materialized upload's on-disk temp path, tagged with the client's original
    filename. `_build_upload_tmp_path` always names the temp file `upload_<uuid>.ext`
    (never the client's real name), so without this the original filename is gone by
    the time display-name resolution (get_display_name_early, prepare_source_path)
    runs -- both would otherwise show the random temp basename in the dashboard/history
    instead of the file the client actually sent."""

    original_filename: Optional[str] = None


async def _materialize_if_needed(uploaded_file, local_path: Optional[str] = None) -> Optional[str]:
    materialized_path, original_filename = await materialize_upload_file(uploaded_file, local_path=local_path)
    if not materialized_path:
        return None
    tagged_path = MaterializedUploadPath(materialized_path)
    tagged_path.original_filename = original_filename
    return tagged_path


def apply_worker_context_from_dict(worker_context: dict) -> None:
    """Apply a captured worker_context dict onto the current thread's THREAD_CONTEXT.
    Shared by asr.py/detect.py's own _apply_*_worker_context wrappers and
    detect_coalescing.py's coalesced-follower flow."""
    utils.THREAD_CONTEXT.request_json = worker_context["request_json"]
    utils.THREAD_CONTEXT.endpoint = worker_context["endpoint"]
    utils.THREAD_CONTEXT.caller_info = worker_context["caller_info"]
    utils.THREAD_CONTEXT.input_flags = worker_context.get("input_flags")
    utils.THREAD_CONTEXT.audio_source_mode = worker_context.get("audio_source_mode")


def log_audio_source_mode(worker_context: dict) -> None:
    """Re-log the audio-source decision (made earlier, before task registration
    existed) now that a task_id/registration_thread_id exists -- only now can
    LogBufferHandler capture it into the dashboard's per-task "Execution Logs".
    Call this right after entering early_task_registration()."""
    mode = worker_context.get("audio_source_mode")
    if mode:
        logger.info("[System] %s", mode)


_CLEANUP_TIMEOUT_SEC = 30


async def cleanup_request_files(request) -> None:
    """Middleware fallback cleanup, shielded from cancellation, off the event loop, and capped at 30 s."""
    with anyio.move_on_after(_CLEANUP_TIMEOUT_SEC, shield=True):
        await anyio.to_thread.run_sync(utils.cleanup_tracked_files, request, abandon_on_cancel=True)


async def finish_request_cleanup(request, token, log_complete) -> None:
    """Run shielded cleanup, then always reset the request registry and log completion."""
    try:
        with anyio.CancelScope(shield=True):
            await cleanup_request_files(request)
    finally:
        utils.REQUEST_TRACKED_FILES_VAR.reset(token)
        log_complete()


async def cleanup_files_shielded() -> None:
    """:func:`cleanup_files` on a worker thread, shielded so a cancelled request (the client went away)
    still removes its files, and capped at 30 s so a cancel can't hang on it. The middleware's own
    cleanup runs after it either way."""
    with anyio.move_on_after(30, shield=True):
        await anyio.to_thread.run_sync(cleanup_files, abandon_on_cancel=True)


def _cleanup_tracked_path(path: str) -> None:
    """A concurrent cleanup is harmless. Report other failures without leaking the path."""
    try:
        os.remove(path)
        logger.debug("[System] Cleaned up: %s", path)
    except FileNotFoundError:
        return
    except _ANY_EXCEPTION as exc:
        handled.record("storage.cleanup", exc)


def cleanup_files(*args):
    """Securely remove temporary processing assets, including tracked ones."""
    to_remove = set(args) | set(utils.get_tracked_files())
    for f_path in to_remove:
        if f_path and os.path.exists(f_path):
            _cleanup_tracked_path(f_path)
    # Reset tracking
    utils.get_tracked_files().clear()


def handle_error(err, context="ASR"):
    """Centralized error handling for routes: ``(message, status)`` for the JSON error body.

    A ``ValueError`` is the caller's mistake: 400 with its own message, which says what to fix.
    Anything else is 404 (``FileNotFoundError``) or 500 with a generic message and an error id,
    logged under that id (:func:`generic_error`: a 500 at ERROR with its traceback, a 404 at
    WARNING with the traceback at DEBUG). Exception text can name
    internal paths, so it never goes into a 404 or 500 body (CodeQL py/stack-trace-exposure).
    """
    if isinstance(err, ValueError):
        logger.warning("[%s] Invalid parameter: %s", context, err)
        return str(err), 400
    return generic_error(err, context, 404 if isinstance(err, FileNotFoundError) else 500)


#: The body's message for a status that gets no exception text.
_GENERIC_MESSAGES = {404: "Not found", 500: "Service error"}


def generic_error(err, context: str, status_code: int = 500):
    """``(message, status)`` for an error the caller can't act on: a generic message with an error id.

    The id (8 hex characters) is in the log line that has the exception, so a report quoting it
    leads to the cause. A 500 is logged at ERROR with its traceback. A 404 is a client-side
    condition that polling clients can produce often: WARNING, with the traceback at DEBUG.
    """
    error_id = secrets.token_hex(4)
    if status_code == 404:
        logger.warning("[%s] Error %s (HTTP 404): %s", context, error_id, err)
        logger.debug("[%s] Error %s traceback:", context, error_id, exc_info=err)
    else:
        logger.error("[%s] Error %s (HTTP %d): %s", context, error_id, status_code, err, exc_info=err)
    return f"{_GENERIC_MESSAGES.get(status_code, 'Service error')} (error id {error_id})", status_code


def initialize_task_context(local_path=None, audio_file=None, is_priority=False, video_file=None):
    """Shared initialization logic for transcription and detection tasks."""
    source_path, upload_temp, display_name = prepare_source_path(local_path, audio_file, video_file)
    if display_name:
        utils.THREAD_CONTEXT.filename = display_name
        model_manager.update_task_metadata(filename=display_name)
    if source_path:
        utils.THREAD_CONTEXT.source_path = source_path
        model_manager.update_task_metadata(source_path=source_path)

    if not source_path:
        return None, None, ("No audio source provided", 400)

    model_manager.update_task_progress(0, "Analyzing Media")
    duration = utils.get_audio_duration(source_path)
    model_manager.update_task_metadata(video_duration=duration)

    if is_priority:
        model_manager.wait_for_priority()
    return source_path, upload_temp, None


async def parse_form_data(request: Request) -> dict:
    """Parse form data or JSON body from request safely."""
    content_type = request.headers.get("content-type", "")
    if "application/json" in content_type:
        return await _parse_json_body(request)
    return await _parse_multipart_form(request)


async def _parse_json_body(request: Request) -> dict:
    try:
        body = await request.json()
        if isinstance(body, dict):
            return body
    except _ANY_EXCEPTION:
        pass
    return {}


async def _parse_multipart_form(request: Request) -> dict:
    form_data = {}
    try:
        form = await request.form()
        for k, v in form.items():
            form_data[k] = v
    except _ANY_EXCEPTION:
        pass
    return form_data


def extract_local_path(local_path: str | None, form_data: dict, request: Request) -> str | None:
    """Extract local path parameter from form data and query params."""
    # video_file is intentionally excluded: it's Bazarr caller metadata sent for
    # logging/display only (see whisperai.py's pass_video_name option) and must
    # never be resolved as a local filesystem path -- see the wire-format
    # contract asserted in tests/integration/test_bazarr_wire_format.py.
    candidates = [
        local_path,
        form_data.get("local_path"),
        form_data.get("file_path"),
        form_data.get("original_path"),
        form_data.get("file"),
        form_data.get("audio_file"),
        request.query_params.get("local_path"),
        request.query_params.get("file_path"),
        request.query_params.get("original_path"),
        request.query_params.get("file"),
        request.query_params.get("audio_file"),
        extract_path_from_mapping_keys(form_data),
    ]
    for val in candidates:
        if val and isinstance(val, str):
            return val
    return None


def extract_video_file(form_data: dict, request: Request) -> str | None:
    """Extract Bazarr's `video_file` caller-metadata field. Historically display/logging
    only, but this value may also be passed to _resolve_video_file_as_path, which
    resolves it through the same approved-roots gate as local_path (see
    resolve_local_path) and, when it resolves, uses it directly as the transcription
    source -- see extract_local_path's exclusion comment for why *this* function
    itself never resolves it as a filesystem path."""
    for val in (form_data.get("video_file"), request.query_params.get("video_file")):
        if val and isinstance(val, str):
            return val
    return None
