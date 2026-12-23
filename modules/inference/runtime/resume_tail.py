"""The rest of a paused whole-file decode, for an engine that cannot decode by clip.

resumable_decode resumes a paused decode by asking for what is left as clips
(``clip_timestamps``) with the decoder's own VAD off, since the clips are the VAD's output.
Only the engines in ``engine_registry.CLIP_TIMESTAMP_ENGINES`` decode clips. INTEL-WHISPER
and OPENAI-WHISPER historically ignored them, so their resume was a whole-file decode from 0 s with no VAD:
on an Arc A380 (2026-12-03) a pause at 604.5 s of a 37-minute episode returned 571 segments
instead of 438, the first ten minutes twice with different text, the output running back to
00:00 halfway through, and 48% more time. WHISPERX refuses clips, so a paused WhisperX job
failed on its resume.

For those engines the rest of the file is cut out from the end of the last kept segment and
decoded with the original call -- the request's own VAD setting, and the language the first
call settled on -- and every segment and word is moved back onto the file's timeline before
anything consumes it, so the live SRT, the progress bar and the next pause all see file
times. The cut sits on a segment end, a boundary the decoder chose itself: everything before
it is in hand and everything after it is decoded once.
"""

from __future__ import annotations

import contextlib
import logging
import os
from types import SimpleNamespace

from modules.core import config, engine_registry
from modules.inference.pipeline import vad

logger = logging.getLogger(__name__)

#: A remainder shorter than this is not decoded. Segment ends are rounded to 0.01 s and a
#: file's duration is measured from its samples, so a decode that reached the end can stop
#: a hair short of it. No word fits in a fifth of a second after the last segment, and Whisper
#: invents one there: 0.12 s left over (2026-12-24) came back as "it.".
END_TOLERANCE_SEC = 0.2


def applies(clips: list | None, model) -> bool:
    """Keep Intel whole-file resumes on a physical slice to preserve the original VAD and language lock."""
    if clips is not None:
        return False
    engine = model_engine(model)
    return engine == engine_registry.ENGINE_INTEL_WHISPER or not engine_registry.engine_takes_clips(engine)


def model_engine(model) -> str:
    """The engine ``model`` actually is, not the one configured.

    With HYBRID_ENGINES each unit runs the engine native to its silicon, so a host whose
    ASR_ENGINE is FASTER-WHISPER still runs INTEL-WHISPER on its Intel GPU and NPU units --
    and a resume there must take the slice. Every engine, and the isolated proxy in front of
    one, carries ``engine_type``; ASR_ENGINE is the answer only for a model that does not.
    """
    return getattr(model, "engine_type", None) or config.ASR_ENGINE


def remaining(last_end: float, duration: float) -> list:
    """What is left as one span from ``last_end``, ``[]`` when the decode reached the end.

    An unknown duration (0) is treated as "more to come": the slice then runs to the end of
    the file, and a decode of nothing returns nothing.
    """
    if duration and last_end >= duration - END_TOLERANCE_SEC:
        return []
    return [{"start": last_end, "end": duration}]


def resumed_call(call: dict, info) -> dict:
    """The original call with the language pinned to the one already in use.

    A language the caller demanded stays as given. An auto-detected one is taken from the
    first call's info -- the decoder's own detection, which an engine like INTEL-WHISPER
    locks after its first chunk -- so the rest of the file is not detected afresh from
    whatever happens to follow the pause point.
    """
    if call.get("language") and not call.get("multilingual"):
        return dict(call)
    return {**call, "language": getattr(info, "language", None) or call.get("language")}


@contextlib.contextmanager
def decoding(model, processed_path: str, call: dict, *, start: float):
    """Decode ``processed_path`` from ``start`` to its end; yields ``(segments, info)``.

    ``segments`` is on the file's timeline. The slice is removed on exit, after the stream is
    closed -- whether it ran out, was abandoned for another pause, or raised.
    """
    logger.info("[ASR] Resuming from %.2fs on a slice of the file: this engine does not decode by clip", start)
    slice_path = vad.extract_slice_to_file(processed_path, start, None)
    stream = None
    try:
        segments, info = model.transcribe(slice_path, **call)
        stream = Shifted(segments, start)
        yield stream, info
    finally:
        if stream is not None:
            stream.close()
        _remove_quietly(slice_path)


class Shifted:
    """A segment stream moved by ``offset`` seconds, words included; ``close`` reaches the
    underlying stream, which is what cancels an isolated worker's decode."""

    def __init__(self, segments, offset: float):
        self._segments = iter(segments)
        self._source = segments
        self._offset = offset
        self._closed = False

    def __iter__(self):
        return self

    def __next__(self):
        return shift_segment(next(self._segments), self._offset)

    def close(self) -> None:
        """Abandon the stream once; a second close (resumable_decode's own) does nothing."""
        if self._closed:
            return
        self._closed = True
        close = getattr(self._source, "close", None)
        if close:
            close()


def shift_segment(segment, offset: float) -> SimpleNamespace:
    """``segment`` with its start, end and every word's timings moved by ``offset``."""
    words = getattr(segment, "words", None)
    return SimpleNamespace(
        start=segment.start + offset,
        end=segment.end + offset,
        text=segment.text,
        words=[shift_word(word, offset) for word in words] if words else words,
        more_ready=getattr(segment, "more_ready", None),
    )


def shift_word(word, offset: float):
    """One word moved by ``offset``, in the shape it came in: a dict from an isolated worker,
    an object from an in-process engine. An untimed word stays untimed (and is dropped later)."""
    if isinstance(word, dict):
        return {**word, "start": _plus(word.get("start"), offset), "end": _plus(word.get("end"), offset)}
    return SimpleNamespace(
        start=_plus(word.start, offset),
        end=_plus(word.end, offset),
        word=word.word,
        probability=getattr(word, "probability", 1.0),
    )


def _plus(value, offset: float):
    return None if value is None else value + offset


def _remove_quietly(path: str) -> None:
    with contextlib.suppress(OSError):
        os.remove(path)
