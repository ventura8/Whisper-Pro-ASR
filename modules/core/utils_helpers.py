"""
Utility Helper Functions for Whisper Pro ASR
"""

import importlib
import json
import logging
import os
import re
import time
from contextlib import suppress

from modules.core import config, file_lease, process_exec

logger = logging.getLogger(__name__)

# Deliberately broad handlers catch through this name: pylint flags a bare `except Exception` and inline disables are banned.
_ANY_EXCEPTION: tuple[type[Exception], ...] = (Exception,)

#: Mirrors real Bazarr's own encode_audio_stream()/get_audio_delay() threshold: ignore
#: delays smaller than 20ms (close to 1 frame at 60fps) to avoid unnecessary filtering.
_STREAM_ALIGNMENT_SYNC_THRESHOLD_MS = 20


def run_ffmpeg_standardization(
    source_path,
    output_path,
    duration,
    ffmpeg_env,
    *,
    input_flags=None,
    flags=None,
    yield_cb=None,
    stream_index=None,
    delay_filter=None,
):
    """Execute FFmpeg command with progress tracking."""
    cfg = ffmpeg_env["cfg"]
    thread_context = ffmpeg_env["thread_context"]
    standard_ffmpeg_cond = ffmpeg_env["standard_ffmpeg_cond"]
    standard_ffmpeg_state = ffmpeg_env["standard_ffmpeg_state"]
    standard_audio_flags = ffmpeg_env["standard_audio_flags"]
    standard_normalization_filters = ffmpeg_env["standard_normalization_filters"]
    format_duration = ffmpeg_env["format_duration"]

    _ = cfg
    is_priority = getattr(thread_context, "is_priority", False)
    _mark_standard_ffmpeg_start(is_priority, standard_ffmpeg_cond, standard_ffmpeg_state)

    if input_flags is None:
        input_flags = getattr(thread_context, "input_flags", None)

    try:
        if flags is None:
            flags = standard_audio_flags
        command = _build_ffmpeg_standardization_cmd(
            source_path,
            output_path,
            flags,
            standard_normalization_filters,
            input_flags,
            stream_index=stream_index,
            delay_filter=delay_filter,
        )
        ffmpeg_timeout = _compute_ffmpeg_timeout(duration)
        _execute_ffmpeg_with_watchdog(command, duration, ffmpeg_timeout, format_duration, yield_cb=yield_cb)
    finally:
        _mark_standard_ffmpeg_end(is_priority, standard_ffmpeg_cond, standard_ffmpeg_state)


def _mark_standard_ffmpeg_start(is_priority: bool, standard_ffmpeg_cond, standard_ffmpeg_state):
    if is_priority:
        return
    with standard_ffmpeg_cond:
        standard_ffmpeg_state["count"] += 1
        logger.debug("[Prep] Incrementing standard FFmpeg count: %d", standard_ffmpeg_state["count"])


def _mark_standard_ffmpeg_end(is_priority: bool, standard_ffmpeg_cond, standard_ffmpeg_state):
    if is_priority:
        return
    with standard_ffmpeg_cond:
        standard_ffmpeg_state["count"] = max(0, standard_ffmpeg_state["count"] - 1)
        logger.debug("[Prep] Decrementing standard FFmpeg count: %d", standard_ffmpeg_state["count"])
        standard_ffmpeg_cond.notify_all()


def _build_ffmpeg_standardization_cmd(
    source_path,
    output_path,
    flags,
    standard_normalization_filters,
    input_flags=None,
    *,
    stream_index=None,
    delay_filter=None,
) -> list[str]:
    command = [
        "ffmpeg",
        "-threads",
        str(config.FFMPEG_THREADS),
        "-thread_queue_size",
        "2048",
        "-err_detect",
        "ignore_err",
        "-fflags",
        "+genpts+discardcorrupt",
        "-y",
        "-loglevel",
        "error",
        "-filter_threads",
        str(config.FFMPEG_THREADS),
    ]
    if config.FFMPEG_HWACCEL.lower() != "none":
        command.extend(["-hwaccel", config.FFMPEG_HWACCEL])
    input_args = []
    if input_flags:
        input_args.extend(input_flags)
    input_args.extend(["-i", source_path])
    # -map is an output-side arg (associated with the -i just added), never an input_flag --
    # only set for server-resolved local_path/video_file sources (see
    # build_stream_alignment_directives), never for uploaded audio_file content.
    output_args = ["-progress", "pipe:1"]
    if stream_index is not None:
        output_args.extend(["-map", f"0:{stream_index}"])
    af_value = standard_normalization_filters
    if delay_filter:
        # Delay correction must run before loudness normalization on audio that
        # hasn't been time-shifted yet -- mirrors Bazarr's own encode_audio_stream()
        # filter ordering (f"adelay=...,{their_downstream_filter}").
        af_value = f"{delay_filter},{standard_normalization_filters}"
    command.extend(input_args + output_args + flags + ["-af", af_value, output_path])
    return command


def _probe_streams_and_packets(source_path: str) -> dict:
    """Single ffprobe call returning audio-stream metadata (index + language tag), the
    first ~30s of audio packet PTS data and the container's start time, mirroring real
    Bazarr's own combined ffprobe invocation. Returns {} on any failure -- callers must
    treat that as "no alignment data available" and fall back to today's unmodified behavior."""
    try:
        cmd = [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "a",
            "-read_intervals",
            "%+30",
            "-show_entries",
            "stream=index:stream_tags=language:packet=stream_index,pts_time:format=start_time",
            "-of",
            "json",
            source_path,
        ]
        return json.loads(process_exec.check_output_text(cmd, timeout=10))
    except _ANY_EXCEPTION as exc:
        logger.debug("[Stream] ffprobe failed for %s: %s", source_path, exc)
        return {}


def _stream_language_matches(stream: dict, target_short: str) -> bool:
    language = stream.get("language")
    return bool(language) and target_short in str(language).lower()


def _find_matching_stream(streams: list[dict], target_short: str) -> dict | None:
    return next((stream for stream in streams if _stream_language_matches(stream, target_short)), None)


def _select_audio_stream_index(streams: list[dict], target_language: str | None) -> int | None:
    """Pick the audio stream whose language tag matches the target language (substring
    match on the first 2 characters, mirroring Bazarr's `target_lang_short in stream_lang`).
    Returns None (no -map, ffmpeg's own default stream selection) when there's no target
    language or no match -- deliberately does NOT fall back to streams[0], since that
    changes nothing from ffmpeg's implicit default."""
    if not streams or not target_language:
        return None
    match = _find_matching_stream(streams, str(target_language)[:2].lower())
    return match.get("index") if match else None


def _extract_audio_streams(probe_result: dict) -> list[dict]:
    streams = probe_result.get("streams") or []
    return [{"index": s.get("index"), "language": (s.get("tags") or {}).get("language")} for s in streams]


def _packet_matches_stream(packet: dict, stream_index: int | None) -> bool:
    return stream_index is None or packet.get("stream_index") == stream_index


def _parse_pts(pts) -> float | None:
    try:
        return float(pts) if pts is not None else None
    except (TypeError, ValueError):
        return None


def _first_packet_pts_for_stream(probe_result: dict, stream_index: int | None) -> float | None:
    packets = probe_result.get("packets") or []
    packet = next((p for p in packets if _packet_matches_stream(p, stream_index)), None)
    return _parse_pts(packet.get("pts_time")) if packet else None


def _seconds_after_start(pts: float, probe_result: dict) -> float:
    """``pts`` counted from the container's start time, as ffmpeg and Bazarr count it: a .ts clock starts at 1.4 s, or hours in.
    Never further below zero than ``pts`` itself. An .mp3 starts at 0.025 s with its first packet at 0, because ffmpeg
    drops the encoder's padding by itself, and trimming that time again would take real sound."""
    start = _parse_pts((probe_result.get("format") or {}).get("start_time")) or 0.0
    # ffprobe gives microseconds, so rounding to them drops only what the subtraction adds.
    return max(round(pts - start, 6), min(pts, 0.0))


def _delay_filter_for_ms(delay_ms: int) -> str | None:
    """Audio that starts late gets silence via adelay, as in Bazarr's encode_audio_stream().
    Delays within the sync threshold are left uncorrected.

    Audio that starts before zero isn't trimmed, unlike there: ffmpeg has already left out what
    the file marks as not played, and it moves any other early start to zero. Trimming after
    that cut off sound that is heard, and every subtitle came early by as much."""
    if delay_ms > _STREAM_ALIGNMENT_SYNC_THRESHOLD_MS:
        # all=1 applies the delay to every channel regardless of channel count --
        # a hardcoded two-value "delay|delay" form only covers stereo and silently
        # leaves extra channels on a multi-channel source (e.g. 5.1) undelayed.
        return f"adelay={delay_ms}:all=1"
    return None


def _should_skip_delay_probe(stream_index: int | None, streams: list[dict]) -> bool:
    """With multiple audio streams and no explicit selection, the "first packet" in
    the interleaved probe output could belong to any of them -- computing a delay
    from it and applying that delay to the whole (ffmpeg-default-track) output
    would silently mis-align a stream we never actually measured."""
    return stream_index is None and len(streams) > 1


def build_stream_alignment_directives(source_path: str, target_language: str | None) -> tuple[int | None, str | None]:
    """Replicate real Bazarr's client-side audio-track selection + delay correction
    (subliminal_patch/providers/whisperai.py's get_audio_delay/encode_audio_stream),
    server-side, for a raw local media file we're about to FFmpeg-process ourselves.
    Unlike there, audio that starts early isn't trimmed (see _delay_filter_for_ms).

    Returns (stream_index_to_map, delay_filter) -- either or both may be None, meaning
    "no adjustment", which produces a byte-for-byte identical ffmpeg command to today's.
    Never raises: any probing failure degrades silently to (None, None)."""
    try:
        probe_result = _probe_streams_and_packets(source_path)
        if not probe_result:
            return None, None
        streams = _extract_audio_streams(probe_result)
        stream_index = _select_audio_stream_index(streams, target_language)
        if _should_skip_delay_probe(stream_index, streams):
            return None, None
        pts = _first_packet_pts_for_stream(probe_result, stream_index)
        if pts is None:
            return stream_index, None
        delay_ms = int(_seconds_after_start(pts, probe_result) * 1000)
        return stream_index, _delay_filter_for_ms(delay_ms)
    except _ANY_EXCEPTION:
        return None, None


def _compute_ffmpeg_timeout(duration: float) -> float:
    return max(300.0, duration * 5.0) if duration > 0 else 300.0


def _execute_ffmpeg_with_watchdog(command, duration, ffmpeg_timeout, format_duration, yield_cb=None):
    progress_state = {
        "last_logged_pct": -10.0,
        "last_stage_pct": -1,
        "final_speed": "N/A",
        "last_yield_time": 0.0,
    }

    def _on_line(line: str):
        _update_ffmpeg_progress_state(line, duration, format_duration, progress_state, yield_cb=yield_cb)

    try:
        process_exec.run_stream(command, timeout=ffmpeg_timeout, on_line=_on_line)
        logger.info("[Prep] FFmpeg finished | Speed: %s", progress_state["final_speed"])
    except process_exec.CommandTimeoutError as exc:
        logger.warning("[Prep] FFmpeg execution exceeded timeout (%.1fs).", ffmpeg_timeout)
        raise RuntimeError(f"FFmpeg standardization timed out after {ffmpeg_timeout}s") from exc
    except process_exec.CommandExecutionError as exc:
        logger.exception("[Prep] FFmpeg failed execution: %s (stderr: %s)", exc, getattr(exc, "stderr", ""))
        raise RuntimeError(f"FFmpeg failed with return code {exc.returncode}") from exc


def _update_ffmpeg_progress_state(line, duration, format_duration, state: dict, yield_cb=None):
    state["final_speed"] = _parse_ffmpeg_speed_line(line, state["final_speed"])
    if "out_time_ms=" not in line:
        return
    if duration > 0:
        stage_pct, logged_pct = _handle_duration_progress(
            line,
            duration,
            (state["last_stage_pct"], state["last_logged_pct"]),
            format_duration,
            yield_cb,
        )
        state["last_stage_pct"] = stage_pct
        state["last_logged_pct"] = logged_pct
        return
    state["last_yield_time"] = _yield_periodically_without_duration(state["last_yield_time"], yield_cb)


def _handle_duration_progress(line, duration, pct_state, format_duration, yield_cb):
    """Parse time progress and publish updates when duration is available."""
    last_stage_pct, last_logged_pct = pct_state
    try:
        time_ms = int(line.split("=")[1].strip())
        time_sec = time_ms / 1000000.0
        pct = (time_sec / duration) * 100
        new_stage_pct = _publish_ffmpeg_stage_if_needed(pct, last_stage_pct, yield_cb)
        new_logged_pct = _log_ffmpeg_progress_if_needed(pct, last_logged_pct, time_sec, duration, format_duration)
        return new_stage_pct, new_logged_pct
    except (ValueError, IndexError):
        return last_stage_pct, last_logged_pct


def _publish_ffmpeg_stage_if_needed(pct: float, last_stage_pct: float, yield_cb=None):
    pct_int = max(0, min(100, int(pct)))
    if pct_int < last_stage_pct + 5:
        return last_stage_pct
    _update_scheduler_ffmpeg_stage(pct_int)
    _run_optional_yield(yield_cb)
    return pct_int


def _update_scheduler_ffmpeg_stage(pct_int: int):
    try:
        scheduler = importlib.import_module("modules.inference.scheduler")
        scheduler.update_task_progress(None, f"FFmpeg ({pct_int}%)")
    except (ImportError, RuntimeError, AttributeError, ValueError, TypeError, KeyError):
        pass


def _log_ffmpeg_progress_if_needed(pct: float, last_logged_pct: float, time_sec: float, duration: float, format_duration):
    if pct - last_logged_pct < 10:
        return last_logged_pct
    logger.info(
        "[Prep] FFmpeg Status: %5.1f%% | %s / %s",
        pct,
        format_duration(time_sec),
        format_duration(duration),
    )
    return pct


def parse_ffmpeg_progress(process, duration, format_duration, yield_cb=None):
    """Parse FFmpeg stdout for progress updates."""
    last_logged_pct = -10
    last_stage_pct = -1
    final_speed = "N/A"
    last_yield_time = 0.0
    while True:
        line = process.stdout.readline()
        if not line:
            break

        final_speed = _parse_ffmpeg_speed_line(line, final_speed)
        if "out_time_ms=" not in line:
            continue
        if duration > 0:
            last_stage_pct, last_logged_pct = _handle_duration_progress(
                line, duration, (last_stage_pct, last_logged_pct), format_duration, yield_cb
            )
        else:
            last_yield_time = _yield_periodically_without_duration(last_yield_time, yield_cb)
    return final_speed


def _parse_ffmpeg_speed_line(line: str, current_speed: str) -> str:
    if "speed=" not in line:
        return current_speed
    try:
        return line.split("=")[1].strip()
    except (ValueError, IndexError):
        return current_speed


def _yield_periodically_without_duration(last_yield_time: float, yield_cb=None) -> float:
    current_time = time.time()
    if current_time - last_yield_time >= 1.0:
        _run_optional_yield(yield_cb)
        return current_time
    return last_yield_time


def _run_optional_yield(yield_cb=None):
    if yield_cb:
        yield_cb()


def secure_remove(file_path):
    """Safely remove a file if it exists, ignoring errors."""
    if file_path and os.path.exists(file_path):
        try:
            os.remove(file_path)
        except _ANY_EXCEPTION:
            pass


def get_pretty_model_name(model_path):
    """Convert technical model identifiers to human-readable names."""
    if not model_path:
        return "Unknown Engine"

    name = str(model_path).rsplit("/", maxsplit=1)[-1]

    # Common mappings (Sorted by specificity to avoid partial matches)
    mappings = {
        "faster-whisper-large-v3": "Whisper Large v3",
        "faster-whisper-medium": "Whisper Medium",
        "faster-whisper-small": "Whisper Small",
        "faster-whisper-base": "Whisper Base",
        "faster-whisper-tiny": "Whisper Tiny",
        "distil-large-v3": "Distil Large v3",
        "distil-medium": "Distil Medium",
        "distil-small": "Distil Small",
        "whisper-tiny": "Whisper Tiny",
        "whisper-base": "Whisper Base",
        "whisper-small": "Whisper Small",
        "whisper-medium": "Whisper Medium",
        "whisper-large": "Whisper Large",
        "UVR-MDX-NET-Inst_HQ_3.onnx": "Vocal Isolation HQ",
        "UVR-MDX-NET-Voc_FT.onnx": "Vocal Isolation FT",
        "silero_vad.onnx": "Silero VAD",
        "whisper": "Whisper Engine",
    }

    for key, pretty in mappings.items():
        if key in name:
            return pretty

    # Cleanup path and return (handle both dashes and underscores)
    return name.replace(".onnx", "").replace("_", " ").replace("-", " ").title()


def validate_audio(file_path):
    """Checks if the audio file is valid (exists and non-empty)."""
    if not file_path or not os.path.exists(file_path):
        return False
    if os.path.getsize(file_path) == 0:
        return False
    return True


#: What the daily rotation leaves behind (logging_setup.get_file_handler): never the live
#: ``whisper_pro.log``, which the handler holds open.
_ROTATED_LOG_NAME = re.compile(r"whisper_pro\.log\.\d{4}-\d{2}-\d{2}")


def cleanup_old_logs(directory, days=7):
    """Delete this service's rotated logs older than ``days``, and nothing else.

    LOG_DIR is STATE_DIR by default and may be shared with other programs, so the task
    history, the statistics and anyone else's files sit beside the logs.
    """
    if not os.path.isdir(directory):
        return
    cutoff = time.time() - (days * 86400)
    for name in _listed(directory):
        if _ROTATED_LOG_NAME.fullmatch(name):
            _prune_file_if_old(directory, name, cutoff)


def _listed(directory: str) -> list[str]:
    """The directory's names; none when it can be written to but not listed."""
    try:
        return os.listdir(directory)
    except OSError as exc:
        logger.warning("[System] Old logs were not cleaned up: %s", exc)
        return []


def _prune_file_if_old(root: str, name: str, cutoff: float):
    file_path = os.path.join(root, name)
    try:
        if os.path.getmtime(file_path) < cutoff:
            os.remove(file_path)
            logger.debug("[System] Pruned old file: %s", name)
    except _ANY_EXCEPTION as e:
        logger.warning("[System] Failed to prune %s: %s", name, e)


def purge_temporary_assets():
    """Purge orphaned transcription files from the temp directory."""
    temp_dir = _resolve_temp_asset_dir()
    if os.path.exists(temp_dir):
        try:
            for name in os.listdir(temp_dir):
                try:
                    _remove_temporary_asset_entry(temp_dir, name)
                except OSError as exc:
                    logger.exception("[System] Cleanup failed for %s: %s", name, exc)
            logger.info("[System] Purged temporary asset cache")
        except OSError as exc:
            logger.exception("[System] Cleanup failed: %s", exc)


def _resolve_temp_asset_dir() -> str:
    return os.path.abspath(config.get_temp_dir())


def _remove_temporary_asset_entry(temp_dir: str, name: str):
    path = os.path.join(temp_dir, name)
    if os.path.isfile(path) and _should_remove_temp_file(name):
        file_lease.remove_if_unused(path)
    elif _is_own_directory(path) and _should_remove_temp_dir(name):
        _purge_tree(path)


def _is_own_directory(path: str) -> bool:
    """A real directory. A link can lead anywhere, the user's history included."""
    return os.path.isdir(path) and not os.path.islink(path)


def _purge_tree(directory: str):
    """Empty ``directory`` except for files a running or paused task still holds."""
    for root, _, files in os.walk(directory, topdown=False):
        for name in files:
            file_lease.remove_if_unused(os.path.join(root, name))
        with suppress(OSError):  # not empty: a held file is still inside
            os.rmdir(root)


def _should_remove_temp_file(name: str) -> bool:
    return name.startswith(("tmp_", "upload_", "whisper_", "processed_")) or name.endswith((".wav", ".mp3", ".tmp", ".json"))


def _should_remove_temp_dir(name: str) -> bool:
    return name.startswith("whisper_") or name in ["preprocessing"]
