"""Word-level timings for the INTEL-WHISPER engine.

OpenVINO GenAI's WhisperPipeline computes word timings itself, from the decoder's
cross-attention over the model's alignment heads (the DTW method openai-whisper uses), but
only on a pipeline built with the ``word_timestamps`` property: that property decomposes the
decoder's fused cross-attention so its scores can be read. A pipeline built without it
rejects ``word_timestamps`` at generate time, and a model whose ``generation_config.json``
has no ``alignment_heads`` rejects it outright. Building with it is opt-in
(``config_intel.INTEL_WORD_TIMESTAMPS``) because the decomposed decoder runs for every
request, not only the ones that want words.

Two things about the result shape this module exists to absorb:

- ``result.words`` is one flat list for the whole generate() call, beside ``result.chunks``
  rather than inside them, so each word has to be put back into the segment it belongs to.
- OpenVINO GenAI decodes in 30-second windows. When a window ends mid-segment, that segment
  is decoded again at the start of the next window, but the first attempt's words are
  already in ``result.words``. Left alone, those words appear twice.
"""

from __future__ import annotations

import json
import logging
import math
import os
from dataclasses import dataclass, replace
from typing import Any, Iterator, Optional

from modules.core import config_intel
from modules.inference.engines.base import SegmentWrapper

logger = logging.getLogger(__name__)

#: The WhisperPipeline constructor property, and the WhisperGenerationConfig field, by name.
WORD_TIMESTAMPS = "word_timestamps"

#: How far before a new window's first word an earlier window's leftover word may start and
#: still be the same speech. Whisper's timestamp grid is 0.02 s and the DTW path is on the
#: same grid, so a re-decoded word lands within a few steps of its first attempt; 0.2 s is
#: ten steps, wide enough for that and far narrower than a spoken word.
REDECODE_TOLERANCE_SEC = 0.2

_WARNED_UNAVAILABLE: list[bool] = []


@dataclass
class IntelWord:
    """One word, shaped like faster-whisper's: text keeps its leading space.

    OpenVINO GenAI reports no per-word probability. 1.0 is what the pipeline already assumes
    for a word that carries none (model_segment_processing._word_dict), so stating it here
    changes nothing downstream; it only keeps the in-process and isolated paths alike.
    """

    start: float
    end: float
    word: str
    probability: float = 1.0


# --- building the pipeline ---------------------------------------------------------------


def has_alignment_heads(model_path: str) -> bool:
    """Whether the model's generation_config.json names the heads word timing reads."""
    try:
        with open(os.path.join(model_path, "generation_config.json"), encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError):
        return False
    return isinstance(data, dict) and bool(data.get("alignment_heads"))


def pipeline_properties(model_path: str) -> dict[str, Any]:
    """The extra WhisperPipeline constructor properties this deployment asks for.

    Empty unless word timestamps are enabled *and* the model can give them; asking for them
    on a model with no alignment heads would only fail every request that wants words.
    """
    if not config_intel.INTEL_WORD_TIMESTAMPS:
        return {}
    if not has_alignment_heads(model_path):
        logger.error(
            "[Intel] INTEL_WORD_TIMESTAMPS is on, but %s has no alignment_heads in its "
            "generation_config.json; word timestamps stay off for this model.",
            model_path,
        )
        return {}
    return {WORD_TIMESTAMPS: True}


def build_pipeline(ov_genai: Any, model_path: str, device: str) -> Any:
    """A WhisperPipeline, built for word timings when that is enabled and possible.

    Word timings are an addition, never a reason to lose the engine: if the device cannot
    build the word-timing pipeline, it is built without, and the failure is logged at ERROR
    so a deployment that asked for words can see why it is not getting them. A plain build
    failure (a corrupted model, a missing plugin) still raises from the plain attempt, so the
    engine's own recovery sees the same error it always did.
    """
    properties = pipeline_properties(model_path)
    if not properties:
        return ov_genai.WhisperPipeline(model_path, device)
    try:
        pipeline = ov_genai.WhisperPipeline(model_path, device, **properties)
    except (RuntimeError, ValueError) as e:
        logger.error("[Intel] Could not build a word-timestamp pipeline on %s (%s); building one without.", device, e)
        return ov_genai.WhisperPipeline(model_path, device)
    logger.info("[Intel] Word timestamps enabled on %s.", device)
    return pipeline


# --- per request --------------------------------------------------------------------------


def built_for_words(gen_config: Any) -> bool:
    """Whether the pipeline this config came from was built with word timestamps.

    The constructor property is folded into the pipeline's own generation config, so
    ``get_generation_config().word_timestamps`` reads back True exactly when it was.
    """
    return getattr(gen_config, WORD_TIMESTAMPS, False) is True


def apply_word_timestamps(gen_config: Any, requested: Optional[bool]) -> None:
    """Ask for words only when the caller did, and only where the pipeline can give them.

    Clearing it on requests that did not ask matters: a pipeline built for words would
    otherwise run the DTW pass on every request, plain Bazarr transcriptions included.
    """
    capable = built_for_words(gen_config)
    if requested and not capable:
        _warn_unavailable_once()
    setattr(gen_config, WORD_TIMESTAMPS, bool(requested) and capable)


def _warn_unavailable_once() -> None:
    if _WARNED_UNAVAILABLE:
        return
    _WARNED_UNAVAILABLE.append(True)
    logger.warning(
        "[Intel] word_timestamps was requested, but this INTEL-WHISPER pipeline was built "
        "without them; returning segment timings only. Set INTEL_WORD_TIMESTAMPS=true to enable."
    )


# --- shaping the result -------------------------------------------------------------------


def words_from_result(result: Any) -> list[IntelWord]:
    """The result's words, in order, with any window's abandoned tail removed."""
    raw = getattr(result, "words", None)
    if not isinstance(raw, (list, tuple)):
        return []
    words = [IntelWord(start=float(w.start_ts), end=float(w.end_ts), word=str(w.word)) for w in raw]
    return drop_redecoded_tails(words)


def drop_redecoded_tails(words: list[IntelWord]) -> list[IntelWord]:
    """Drop the words of a segment a window abandoned and the next window decoded again.

    Within one window, word starts never go backwards. A start earlier than the last kept
    word's is therefore the next window re-decoding speech the previous window already
    produced words for. The earlier attempt's words from that point on are dropped and the
    re-decoded ones kept, because the re-decoded text is what the segments contain.
    """
    kept: list[IntelWord] = []
    for word in words:
        _pop_superseded(kept, word.start)
        kept.append(word)
    return kept


def _pop_superseded(kept: list[IntelWord], start: float) -> None:
    if not kept or kept[-1].start <= start:
        return
    while kept and kept[-1].start >= start - REDECODE_TOLERANCE_SEC:
        kept.pop()


def attach_words(segments: list[Any], words: list[IntelWord]) -> list[list[IntelWord]]:
    """Each segment's words: every word goes to the segment it overlaps most.

    Overlap rather than containment, because segment and word timings come from different
    mechanisms (timestamp tokens and DTW) and disagree by a few hundredths at boundaries.
    A word that overlaps nothing has a negative overlap with every segment, the least
    negative being the nearest one, so it still lands beside its neighbours.
    """
    buckets: list[list[IntelWord]] = [[] for _ in segments]
    if not segments:
        return buckets
    for word in words:
        buckets[_best_segment(segments, word)].append(word)
    return buckets


def _best_segment(segments: list[Any], word: IntelWord) -> int:
    return max(range(len(segments)), key=lambda i: _overlap(segments[i], word))


def _overlap(segment: Any, word: IntelWord) -> float:
    return min(_segment_end(segment), word.end) - max(segment.start, word.start)


def _segment_end(segment: Any) -> float:
    """A segment's end, treating OpenVINO's unclosed-segment marker (end -1.0) as open."""
    return segment.end if segment.end >= segment.start else math.inf


def on_timeline(segments: list[Any], words: list[IntelWord], offset: float) -> Iterator[SegmentWrapper]:
    """The chunk's segments moved onto the file's timeline, each carrying its words."""
    for segment, seg_words in zip(segments, attach_words(segments, words)):
        yield SegmentWrapper(
            start=segment.start + offset,
            end=segment.end + offset,
            text=segment.text,
            words=[replace(w, start=w.start + offset, end=w.end + offset) for w in seg_words] or None,
        )
