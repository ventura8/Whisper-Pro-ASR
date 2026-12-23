"""Shorter INTEL-WHISPER decodes on a device that is slow.

The engine decodes up to ``INTEL_ASR_CHUNK_DURATION`` of audio in one call and reports nothing
until that call returns, while the parent gives up on a worker that is silent for
``ASR_WORKER_CALL_TIMEOUT_SEC``. An Arc A310 (2026-12-23) needed 22 minutes for each 5 minutes
of audio; one decode passed the 30-minute limit, and six hours of finished work was lost with
it. The time each decode takes is measured, and the next ones are cut to stay far below the
limit. A device that decodes faster than half of real time keeps its whole chunks.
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


def _longest(pace: float) -> int:
    """The samples one decode may hold, or 0 for no limit."""
    if pace <= 0 or LONGEST_DECODE_SEC <= 0:
        return 0
    return round(max(LONGEST_DECODE_SEC / pace, SHORTEST_SEC) * SAMPLE_RATE)


def _quietest(audio: np.ndarray, target: int) -> int:
    """The middle of the quietest moment around ``target``, so that no word is cut."""
    first, stop = target - _REACH, target + _REACH
    moments = audio[first:stop].reshape(-1, _MOMENT)
    return first + int(np.argmin(np.square(moments).mean(axis=1))) * _MOMENT + _MOMENT // 2
