"""A decode that gives the worker back when it is paused, and picks up where it stopped.

Cooperative preemption pauses a transcription so a priority task -- language detection for a
subtitle client, typically -- can borrow its hardware unit. The pause used to happen *inside*
the decode's segment stream: the consumer blocked between two segments while the worker
channel stayed open, and an isolated engine holds the channel lock for the life of a stream.
On a host with one unit and one worker, the priority task then needed that same channel for
its own detection, and waited for it forever while the paused task waited for the priority
task. Measured on the Intel NUC (2026-09-12): one detect-language request from Bazarr
during a long-form transcription wedged the service for hours -- 41 requests queued, the
health check unanswered, load average 0.2.

The channel was built for the opposite: abandoning a stream cancels the worker-side decode
and keeps the model loaded, so a pause can cost the channel nothing. This module is that
contract's consumer. A decode asks, before each segment, whether a pause is pending; when
one is, it closes the stream, waits in the ordinary preemption flow, and then issues a new
call for what is left -- the remaining clips from the end of the last consumed segment, or,
for a whole-file decode, the speech the VAD finds after that point. Segments already in hand
are kept; nothing is decoded twice.

Clips are only for engines that decode them (engine_registry.CLIP_TIMESTAMP_ENGINES). A
whole-file decode on any other engine resumes on a slice of the file from the same point,
with its original call (resume_tail): handed clips, INTEL-WHISPER and OPENAI-WHISPER decoded
the whole file again from 0 s without VAD, and WHISPERX failed.
"""

from __future__ import annotations

import contextlib
import logging

from modules.core import config
from modules.inference.pipeline import vad
from modules.inference.runtime import model_segment_processing, resume_tail, speech_clips
from modules.inference.runtime.concurrency import _determine_preemption_needed, _get_current_task_info

logger = logging.getLogger(__name__)


def preemption_pending() -> bool:
    """Whether a priority task has asked for this task's unit -- without waiting for anything.

    The blocking check (:func:`concurrency._check_preemption`) is what a task calls once it
    holds no worker channel; this is what it asks while it still does.
    """
    _, _, unit_id, _, is_priority, _ = _get_current_task_info()
    if is_priority or not unit_id:
        return False
    return _determine_preemption_needed(unit_id)[0]


class _PausePending(Exception):
    """Raised from inside a worker stream to abandon it; the blocking wait follows outside."""


def _abandon_if_pause_pending() -> None:
    if preemption_pending():
        raise _PausePending


def separate(preprocessor, audio_path: str, *, force: bool, stage: str, preemption_check) -> str:
    """Run vocal isolation on ``preprocessor``, releasing its worker whenever a pause is pending.

    An isolated preprocessing manager streams its separation over a channel it holds for the
    stream's life, and its ``yield_cb`` contract is that a callback which *raises* cancels the
    worker-side separation and frees the channel. The pipeline's blocking check inside that
    stream is what deadlocked the NUC's second run (the priority task's own montage UVR needed
    the channel). So the yield only asks; when a pause is pending it abandons the stream, the
    ordinary wait runs with the channel free, and the separation is requested again: the worker
    kept what it had finished (``separation_progress``) and continues from there. An
    in-process manager has no channel and keeps the blocking yield it always had.
    """
    if getattr(preprocessor, "yield_may_block", True):
        return preprocessor.preprocess_audio(audio_path, force=force, yield_cb=preemption_check, stage=stage)
    while True:
        try:
            return preprocessor.preprocess_audio(audio_path, force=force, yield_cb=_abandon_if_pause_pending, stage=stage)
        except _PausePending:
            logger.info("[UVR] Paused during %s; the preprocessing worker is released for the priority task", stage)
            preemption_check()
            logger.info("[UVR] Resuming %s with the finished part kept", stage)


def decode(model, processed_path: str, call: dict, clips: list | None, *, consume: dict, progress_window=None) -> tuple:
    """Run one decoder call to completion, pausing and resuming as many times as it takes.

    ``call`` is the transcribe kwargs for the whole span; ``clips`` the padded regions it
    covers (None for a whole-file call). Returns ``(segments, info)`` with ``info`` from the
    first call, which is the one that detected the language.
    """
    results: list = []
    info = None
    remaining = None
    tail = resume_tail.applies(clips, model)
    while True:
        with _transcribed(model, processed_path, call, remaining, info=info, tail=tail) as (segments, call_info):
            info = info or call_info
            part, paused = _consume(segments, info, consume, progress_window)
        results.extend(part)
        spans = _decoded_so_far(clips, remaining)
        context = {"spans": spans, "results": results, "info": info, "call": call, "path": processed_path, "tail": tail}
        remaining = _pause(segments, consume, **context) if paused else []
        if not remaining:
            return results, info


@contextlib.contextmanager
def _transcribed(model, processed_path: str, call: dict, remaining: list | None, *, info, tail: bool):
    """``(segments, info)`` for the next pass: the call itself, the call narrowed to the
    remaining clips, or -- on an engine that ignores clips -- the call on a slice of the file
    from where the last pass stopped, removed again once the stream is consumed or abandoned."""
    if remaining is None or not tail:
        yield model.transcribe(processed_path, **_options(call, remaining))
        return
    with resume_tail.decoding(model, processed_path, resume_tail.resumed_call(call, info), start=remaining[0]["start"]) as opened:
        yield opened


def _consume(segments, info, consume: dict, progress_window) -> tuple:
    return model_segment_processing.consume_until_pause(
        segments,
        info,
        consume["task"],
        diarize=consume["diarize"],
        pause_pending=consume.get("pause_pending") or (lambda: False),
        progress_window=progress_window,
    )


def _pause(segments, consume: dict, *, spans: list | None, results: list, info, call: dict, path: str, tail: bool) -> list:
    """Release the worker, wait out the pause, and say what is left to decode.

    Empty when the pause came after the last clip's last segment: what is past it is audio
    the clips excluded, and decoding it would invent speech into that silence.
    """
    _close(segments)
    logger.info("[ASR] Paused after %d segment(s); the worker is released for the priority task", len(results))
    consume["preemption_check"]()
    remaining = _left(spans, results, info, path, call=call, tail=tail)
    if remaining:
        logger.info("[ASR] Resuming: %d %s left to decode", len(remaining), "slice" if tail else "clip(s)")
    else:
        logger.info("[ASR] Resuming with nothing left to decode")
    return remaining


def _close(segments) -> None:
    """Abandon the stream: the channel cancels the worker-side decode and frees the lock."""
    close = getattr(segments, "close", None)
    if close:
        close()


def _decoded_so_far(clips: list | None, remaining: list | None) -> list | None:
    """The spans the last call was asked for: the original clips until a pause narrowed them."""
    return clips if remaining is None else remaining


def _options(call: dict, remaining: list | None) -> dict:
    """The call for what is left: the original one on the first pass -- it already carries its
    clips, so merging them again would only log the decode twice -- and the remainder after."""
    if remaining is None:
        return call
    return {**call, **speech_clips.decode_options(remaining)}


def _left(spans: list | None, results: list, info, processed_path: str, *, call: dict, tail: bool) -> list:
    """What the next pass decodes. With ``tail`` (an engine that ignores clips) it is one span
    from the last consumed segment's end to the end of the file, decoded as a slice with the
    call's own VAD setting, so nothing is scanned here; otherwise the remaining clips."""
    if tail:
        return resume_tail.remaining(_last_end(results), _duration(info))
    return _remaining(spans, results, info, processed_path, vad_filter=bool(call.get("vad_filter")))


def _last_end(results: list) -> float:
    return max((float(seg["end"]) for seg in results), default=0.0)


def _duration(info) -> float:
    return float(getattr(info, "duration", 0.0) or 0.0)


def _remaining(clips: list | None, results: list, info, processed_path: str, *, vad_filter: bool) -> list:
    """What is still undecoded after ``results``: clips past the last consumed segment.

    A whole-file call has no clips to trim. With ``vad_filter`` on, the remainder is scanned
    with the decode VAD's own settings -- the same speech the call would have compacted --
    and decoded as clips from the pause point on; with it off the caller asked for every
    sample decoded, so the remainder is one clip to the end of the file. Empty when nothing
    is left, and the caller returns then: an empty seek list must never reach the decoder,
    which reads it as the whole file.
    """
    last_end = _last_end(results)
    duration = _duration(info)
    if clips is not None:
        spans = clips
    elif vad_filter:
        spans = _speech_after(processed_path, last_end, duration)
    else:
        spans = [{"start": last_end, "end": duration}]
    return _after(spans, last_end)


def _after(spans: list, last_end: float) -> list:
    """The spans past ``last_end``, the one straddling it trimmed to start there."""
    return [{"start": max(float(c["start"]), last_end), "end": float(c["end"])} for c in spans if float(c["end"]) > last_end]


def _speech_after(processed_path: str, start: float, duration: float) -> list:
    """The decode VAD's speech regions from ``start`` to the end of the file, padded."""
    regions = vad.get_speech_timestamps_from_path(
        processed_path,
        config.VAD_THRESHOLD,
        min_silence_duration_ms=config.VAD_MIN_SILENCE_DURATION_MS,
        speech_pad_ms=config.VAD_SPEECH_PAD_MS,
        start_offset=start,
        duration=max(duration - start, 0.0) or None,
    )
    return [{"start": float(r["start"]), "end": float(r["end"])} for r in regions]
