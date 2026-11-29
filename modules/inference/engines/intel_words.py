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
import statistics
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
    """Each segment's words, matched by text, or by time when the text does not line up.

    The words and the segments come from the same decoded tokens, so in order they spell the
    same text, and filling each segment with words until its own text is used up puts every
    word exactly where the decoder did. Timing alone could not: segment boundaries come from
    timestamp tokens and word times from DTW, and on a real film (Cars, Arc A380) a third of
    segments lost a boundary word to their neighbour when words went to the segment they
    overlapped most. Overlap stays as the fallback for a result whose words and segments do
    not spell the same text.
    """
    if not segments:
        return []
    if _spells_the_same(segments, words):
        return _attach_by_text(segments, words)
    logger.debug("[Intel] Words and segments differ in text; attaching words by time.")
    return _attach_by_overlap(segments, words)


def _letters(text: str) -> str:
    """Text reduced to what both sides certainly share: letters and digits, case folded."""
    return "".join(ch for ch in text.casefold() if ch.isalnum())


def _spells_the_same(segments: list[Any], words: list[IntelWord]) -> bool:
    return "".join(_letters(seg.text) for seg in segments) == "".join(_letters(w.word) for w in words)


def _attach_by_text(segments: list[Any], words: list[IntelWord]) -> list[list[IntelWord]]:
    budgets = [len(_letters(seg.text)) for seg in segments]
    buckets: list[list[IntelWord]] = [[] for _ in segments]
    index, used = 0, 0
    for word in words:
        index, used = _next_open_segment(budgets, index, used)
        buckets[index].append(word)
        used += len(_letters(word.word))
    return buckets


def _next_open_segment(budgets: list[int], index: int, used: int) -> tuple[int, int]:
    """Move past segments whose text is used up, carrying over a word that straddled one."""
    while index < len(budgets) - 1 and used >= budgets[index]:
        used -= budgets[index]
        index += 1
    return index, used


def _attach_by_overlap(segments: list[Any], words: list[IntelWord]) -> list[list[IntelWord]]:
    """Every word to the segment it overlaps most; a word in a gap, to the nearest one.

    A word that overlaps nothing has a negative overlap with every segment, the least
    negative being the nearest one, so it still lands beside its neighbours.
    """
    buckets: list[list[IntelWord]] = [[] for _ in segments]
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


# --- the openai-whisper word-timing rules OpenVINO GenAI leaves out --------------------------
#
# openai-whisper and faster-whisper run the same DTW as OpenVINO GenAI, then adjust the result
# in add_word_timestamps. OpenVINO GenAI ports only the first of those adjustments (long words
# truncated at sentence boundaries). The rest exist because DTW lets the first word after a
# pause absorb the silence before it, and that is exactly what INTEL-WHISPER showed against
# Parakeet on the same audio: first words after a pause 0.47 s early (median), against 0.26 s
# for FASTER-WHISPER, while words inside a phrase were 0.19 s and 0.18 s early on both. The
# rules below are faster-whisper's, with its thresholds, so INTEL words behave like the
# engine users already compare them with.

#: Longest a median word may count as, so one drawn-out word cannot loosen every limit.
MEDIAN_WORD_CAP_SEC = 0.7

#: How far a first or last word may reach past its segment before the segment boundary wins.
SEGMENT_REACH_SEC = 0.5


@dataclass(frozen=True)
class _Durations:
    median: float
    longest: float


def _durations(buckets: list[list[IntelWord]]) -> Optional[_Durations]:
    spans = [w.end - w.start for bucket in buckets for w in bucket if w.end > w.start]
    if not spans:
        return None
    median = min(MEDIAN_WORD_CAP_SEC, statistics.median(spans))
    return _Durations(median=median, longest=median * 2.0)


def apply_whisper_word_rules(segments: list[Any], buckets: list[list[IntelWord]]) -> None:
    """Adjust word times in place the way faster-whisper does after DTW.

    Segment times are left alone, so a request that asks for words gets the same segments as
    one that does not.
    """
    durations = _durations(buckets)
    if durations is None:
        return
    last_speech = 0.0
    for segment, words in zip(segments, buckets):
        if words:
            _limit_after_pause(words, last_speech, durations)
            _keep_within_segment(segment, words, durations)
            last_speech = words[-1].end


def _paused_and_stretched(words: list[IntelWord], last_speech: float, durations: _Durations) -> bool:
    """A first word after a pause, stretched over it (alone or together with the second)."""
    first = words[0]
    if first.end - last_speech <= durations.median * 4:
        return False
    if first.end - first.start > durations.longest:
        return True
    return len(words) > 1 and words[1].end - first.start > durations.longest * 2


def _limit_after_pause(words: list[IntelWord], last_speech: float, durations: _Durations) -> None:
    """Hold the first (and second) word after a pause to twice the median word length."""
    if not _paused_and_stretched(words, last_speech, durations):
        return
    first = words[0]
    if len(words) > 1 and words[1].end - words[1].start > durations.longest:
        boundary = max(words[1].end / 2, words[1].end - durations.longest)
        first.end = words[1].start = boundary
    first.start = max(0.0, first.end - durations.longest)


def _keep_within_segment(segment: Any, words: list[IntelWord], durations: _Durations) -> None:
    """Prefer the segment's own start and end when its first or last word overshoots them."""
    first, last = words[0], words[-1]
    if segment.start < first.end and segment.start - SEGMENT_REACH_SEC > first.start:
        first.start = max(0.0, min(first.end - durations.median, segment.start))
    end = _segment_end(segment)
    if end > last.start and end + SEGMENT_REACH_SEC < last.end:
        last.end = max(last.start + durations.median, end)


def on_timeline(segments: list[Any], words: list[IntelWord], offset: float) -> Iterator[SegmentWrapper]:
    """The chunk's segments moved onto the file's timeline, each carrying its words."""
    buckets = attach_words(segments, words)
    apply_whisper_word_rules(segments, buckets)
    for segment, seg_words in zip(segments, buckets):
        yield SegmentWrapper(
            start=segment.start + offset,
            end=segment.end + offset,
            text=segment.text,
            words=[replace(w, start=w.start + offset, end=w.end + offset) for w in seg_words] or None,
        )
