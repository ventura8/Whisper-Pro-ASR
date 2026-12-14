"""Pad an INTEL chunk to whole 30-second windows so OpenVINO GenAI never decodes a sliver.

OpenVINO GenAI decodes in 30-second windows. Audio that ends a few samples past a window
boundary leaves a last window of almost nothing, and with word timestamps on its DTW pass
then aligns over (next to) no audio frames and crashes the process with SIGSEGV
(openvino-genai 2026.5.1, CPU and GPU alike; openvinotoolkit/openvino.genai#5262).
Reproduced with nothing but zeros: 120 s + 171 samples crashes, 120 s exactly does not;
without word timestamps the same input decodes. Plugin windows cut from films ended like that.

Output can differ from an unpadded decode only in the last, partial window: Whisper's text
invented in trailing silence may change, and ends no longer run past the audio.

The engine calls :func:`generate` in place of ``pipeline.generate`` for each chunk.

Zeros added at the end change nothing the decoder hears before them, but Whisper invents text
in silence ("Thank you."), so everything that starts in the padding is dropped again and ends
are held to the real audio.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np

SAMPLE_RATE = 16000
WINDOW_SAMPLES = 30 * SAMPLE_RATE


def padded(audio: Any) -> tuple[Any, float]:
    """``(audio padded with zeros to whole 30-second windows, the original length in seconds)``.

    Anything but a NumPy array is passed through as it is.
    """
    if not isinstance(audio, np.ndarray):
        return audio, 0.0
    original = len(audio) / SAMPLE_RATE
    short = -len(audio) % WINDOW_SAMPLES
    if not short:
        return audio, original
    return np.concatenate([audio, np.zeros(short, dtype=audio.dtype)]), original


def trimmed(result: Any, original_sec: float) -> Any:
    """``result`` without the chunks and words that start in the padding, their ends held to the audio.

    Returns a plain object carrying what the engine reads (``chunks``, ``words``, ``language``);
    the result itself is returned unchanged when nothing was padded.
    """
    return SimpleNamespace(
        chunks=_within(getattr(result, "chunks", None), original_sec),
        words=_within(getattr(result, "words", None), original_sec),
        language=getattr(result, "language", None),
    )


def _within(items: Any, end_sec: float) -> Any:
    """The items that start before ``end_sec``, held to it; None stays None."""
    if items is None:
        return None
    return [_held(item, end_sec) for item in items if float(item.start_ts) < end_sec]


def _held(item: Any, end_sec: float) -> Any:
    """A chunk or word whose end does not pass ``end_sec`` (an open end, -1, stays open)."""
    end = float(item.end_ts)
    if end <= end_sec:
        return item
    return SimpleNamespace(**{**_fields(item), "end_ts": end_sec})


def _fields(item: Any) -> dict[str, Any]:
    names = ("start_ts", "end_ts", "text", "word", "token_ids")
    return {name: getattr(item, name) for name in names if hasattr(item, name)}


def generate(pipeline: Any, audio: Any, gen_config: Any) -> Any:
    """``pipeline.generate`` on ``audio`` padded to whole windows, with the padding's output dropped."""
    window_audio, original_sec = padded(audio)
    result = pipeline.generate(window_audio, gen_config)
    return result if window_audio is audio else trimmed(result, original_sec)
