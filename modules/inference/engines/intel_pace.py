"""Where INTEL-WHISPER cuts the audio: shorter decodes on a slow device, and no cut inside a word.

The engine decodes up to ``INTEL_ASR_CHUNK_DURATION`` of audio in one call and reports nothing
until that call returns, while the parent gives up on a worker that is silent for
``ASR_WORKER_CALL_TIMEOUT_SEC``. An Arc A310 (2026-12-23) needed 22 minutes for each 5 minutes
of audio; one decode passed the 30-minute limit, and six hours of finished work was lost with
it. The time each decode takes is measured, and the next ones are cut to stay far below the
limit. A device that decodes faster than half of real time keeps its whole chunks.

A chunk ends in a silence the VAD found. Speech without one was cut at a fixed second, through a
word, which came out wrong on both sides. Such an edge moves to the quietest moment nearby. Fast
speech may not have one, so the end of that decode is open: its last line, which may be cut, is held
back, and the next decode starts where the line before it ended and hears those words whole.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from modules.core import config_paths

SAMPLE_RATE = 16000
#: One Whisper window: the decode costs at least this much audio.
WINDOW_SEC = 30.0
#: Shorter decodes would give the model too little context.
SHORTEST_SEC = 60.0
#: A line is held back only when the lines before it cover this much, so that decoding moves on.
PROGRESS_SEC = 10.0
#: How far a cut may move to find a quiet moment, and how long that moment is.
_REACH = 5 * SAMPLE_RATE
_MOMENT = SAMPLE_RATE // 5

#: The time one decode may take: a third of the limit, so that one three times slower still fits.
LONGEST_DECODE_SEC = config_paths.float_env("ASR_WORKER_CALL_TIMEOUT_SEC", 1800.0, minimum=0.0) / 3


def measured(elapsed_sec: float, samples: int) -> float:
    """Seconds of decoding for each second of audio."""
    return elapsed_sec / max(samples / SAMPLE_RATE, WINDOW_SEC)


def parts(audio: Any, pace: float) -> list[tuple[int, int]]:
    """``(first, stop)`` samples of the decodes ``audio`` is split into; one when it is fast enough."""
    longest = _longest(pace)
    cuts = [0]
    while longest and len(audio) - cuts[-1] > longest + _REACH:
        cuts.append(_quietest(audio, cuts[-1] + longest))
    return list(zip(cuts, [*cuts[1:], len(audio)], strict=True))


def quiet_points(audio: Any, points: list[float], speech: list[dict]) -> list[float]:
    """``points`` with those that fall inside speech moved to a quiet moment; the ends stay."""
    end = len(audio) / SAMPLE_RATE
    moved = [_moved(audio, start, at, end) if _in_speech(at, speech) else at for start, at in zip(points, points[1:-1], strict=False)]
    return [points[0], *moved, points[-1]]


def quiet_spans(audio: Any, spans: list[tuple[float, float]], clips: list[float]) -> list[tuple[float, float]]:
    """``spans`` with the edges inside a clip moved to a quiet moment. A clip's own edges stay."""
    edges = {at: _moved(audio, start, at, _clip_end(clips, at)) for start, at in spans}
    return [(edges.get(start, start), edges[end]) for start, end in spans]


def point_blocks(audio: Any, points: list[float], speech: list[dict]) -> list[tuple[float, float, bool]]:
    """``(start, end, open_end)`` for each chunk between ``points``; an end inside speech is open."""
    quiet = quiet_points(audio, points, speech)
    opened = [*(_in_speech(at, speech) for at in points[1:-1]), False]
    return list(zip(quiet[:-1], quiet[1:], opened, strict=True))


def span_blocks(audio: Any, spans: list[tuple[float, float]], clips: list[float]) -> list[tuple[float, float, bool]]:
    """The same for decodes by clip; the end of a clip, or of the audio, is never open."""
    last = len(spans) - 1
    opened = [index < last and _clip_end(clips, end) != end for index, (_, end) in enumerate(spans)]
    return [(*span, is_open) for span, is_open in zip(quiet_spans(audio, spans, clips), opened, strict=True)]


def earlier(start: float, resume: float | None) -> float:
    """Where a decode starts: at a held back line when there is one."""
    return start if resume is None else min(start, resume)


def hold_back(lines: list, start: float, open_end: bool) -> tuple[list, float | None]:
    """``(lines to deliver, where the next decode starts)``; ``None`` when nothing is held back."""
    if not open_end or not lines:
        return lines, None
    *kept, cut = lines
    resume = kept[-1].end if kept else cut.start
    if resume - start < PROGRESS_SEC:
        return lines, None
    return kept, resume


def _clip_end(clips: list[float], at: float) -> float:
    """The end of the clip ``at`` lies inside, or ``at`` on an edge, which spans round to a sample."""
    inside = (end for start, end in zip(clips[::2], clips[1::2], strict=True) if start + 0.001 < at < end - 0.001)
    return next(inside, at)


def _in_speech(at: float, speech: list[dict]) -> bool:
    """True as well when nothing is known about the speech."""
    return not speech or any(region["start"] < at < region["end"] for region in speech)


def _moved(audio: np.ndarray, start: float, at: float, end: float) -> float:
    """The quietest moment around ``at``, between ``start`` and ``end``; ``at`` when there is no room."""
    target, stop = round(at * SAMPLE_RATE), min(len(audio), round(end * SAMPLE_RATE))
    if target - round(start * SAMPLE_RATE) <= 2 * _REACH or stop - target < _MOMENT:
        return at
    return _quietest(audio[:stop], target) / SAMPLE_RATE


def _longest(pace: float) -> int:
    """The samples one decode may hold, or 0 for no limit."""
    if pace <= 0 or LONGEST_DECODE_SEC <= 0:
        return 0
    return round(max(LONGEST_DECODE_SEC / pace, SHORTEST_SEC) * SAMPLE_RATE)


def _quietest(audio: np.ndarray, target: int) -> int:
    """The middle of the quietest moment around ``target``, so that no word is cut."""
    first, stop = target - _REACH, target + _REACH
    whole = (min(stop, len(audio)) - first) // _MOMENT * _MOMENT
    moments = audio[first:][:whole].reshape(-1, _MOMENT)
    return first + int(np.argmin(np.square(moments).mean(axis=1))) * _MOMENT + _MOMENT // 2
