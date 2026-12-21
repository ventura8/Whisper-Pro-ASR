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

import bisect
import difflib
import json
import logging
import math
import os
import statistics
from collections import Counter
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
#: ten steps, wide enough for that and far narrower than a spoken word. Only a word that
#: spells the same as the incoming one counts: a different word that close is the speech
#: just before the re-decode, which the next window does not repeat.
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
        logger.exception("[Intel] Could not build a word-timestamp pipeline on %s (%s); building one without.", device, e)
        return ov_genai.WhisperPipeline(model_path, device)
    logger.info("[Intel] Word timestamps enabled on %s.", device)
    return pipeline


#: The top-level response field that says how much of the DTW lead the server has already
#: added back to the words (INTEL_WORD_LEAD_SEC, so 0 when the correction is off). A client
#: that corrects word times itself reads it so a correction is never applied twice.
LEAD_MARKER = "word_lead_corrected_sec"


def lead_marker(engine: str, segments: list[Any]) -> dict[str, float]:
    """``{LEAD_MARKER: lead}`` for an INTEL-WHISPER answer that carries words, else empty.

    ``engine`` is the engine that served the request (with HYBRID_ENGINES a unit's engine can
    differ from ASR_ENGINE). Only answers with words get the marker: a segment-only answer has
    nothing the lead applies to, and another engine's words were never corrected. The value is
    the configured lead, the most any word moved; a word near the end of its audio moved less.
    """
    if engine != "INTEL-WHISPER" or not any(isinstance(seg, dict) and seg.get("words") for seg in segments):
        return {}
    return {LEAD_MARKER: config_intel.INTEL_WORD_LEAD_SEC}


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


def words_from_result(result: Any, ends: tuple[float, ...] = (math.inf,)) -> list[IntelWord]:
    """The result's words, in order, with any window's abandoned tail removed, then moved later.

    Each word moves INTEL_WORD_LEAD_SEC later, but never past the end of the audio it was
    spoken in: ``ends`` are where that audio ends, ascending, on the chunk's own timeline (the
    engine passes the chunk's length). A word closer than the lead to its end moves only as
    far as that end, so every word keeps its length and none passes the end of its audio.
    Re-decoded tails are removed first, on the decoder's own times.
    """
    raw = getattr(result, "words", None)
    if not isinstance(raw, (list, tuple)):
        return []
    words = drop_redecoded_tails([IntelWord(start=float(w.start_ts), end=float(w.end_ts), word=str(w.word)) for w in raw])
    lead = config_intel.INTEL_WORD_LEAD_SEC
    shifts = _ordered_shifts(words, [_capped_shift(word, lead, ends) for word in words])
    return [replace(word, start=word.start + shift, end=word.end + shift) for word, shift in zip(words, shifts)]


def _capped_shift(word: IntelWord, lead: float, ends: tuple[float, ...]) -> float:
    """``lead``, or less, so the moved word ends no later than its audio does."""
    return max(0.0, min(lead, _end_for(word.start, ends) - word.end))


def _ordered_shifts(words: list[IntelWord], shifts: list[float]) -> list[float]:
    """Cap each shift by the next word's, so an end-of-audio cap never reorders or overlaps.

    Near the end of the audio a later word can move less than the one before it; moved
    independently, (29.5-29.6, 29.6-30.0) with a 30 s end would become (29.67-29.77,
    29.6-30.0). Walking backwards, a word may move at most as far as it takes to reach the
    next word's moved start, which keeps both order and the gap (or overlap) it had.
    """
    ordered = list(shifts)
    for index in range(len(words) - 2, -1, -1):
        gap = max(0.0, words[index + 1].start - words[index].end)
        ordered[index] = min(ordered[index], ordered[index + 1] + gap)
    return ordered


def _end_for(start: float, ends: tuple[float, ...]) -> float:
    """The first of ``ends`` at or after ``start``: where the audio a word starts in ends."""
    index = bisect.bisect_left(ends, start)
    return ends[index] if index < len(ends) else ends[-1]


def drop_redecoded_tails(words: list[IntelWord]) -> list[IntelWord]:
    """Drop the words of a segment a window abandoned and the next window decoded again.

    Within one window, word starts never go backwards. A start earlier than the last kept
    word's is therefore the next window re-decoding speech the previous window already
    produced words for. The earlier attempt's words from that point on are dropped and the
    re-decoded ones kept, because the re-decoded text is what the segments contain.

    Every earlier word starting at or after the incoming word is dropped. A word starting
    just before it, within REDECODE_TOLERANCE_SEC, is dropped only when it spells the same as
    the incoming word (the same word, re-decoded a few grid steps later). Dropping every word
    in that window, whatever it said, also took the word spoken just before the re-decode,
    which nothing restores afterwards.
    """
    kept: list[IntelWord] = []
    for word in words:
        _pop_superseded(kept, word)
        kept.append(word)
    return kept


def _pop_superseded(kept: list[IntelWord], incoming: IntelWord) -> None:
    if not _goes_backwards(kept, incoming):
        return
    while kept and kept[-1].start >= incoming.start:
        kept.pop()
    if _repeats_just_before(kept, incoming):
        kept.pop()


def _goes_backwards(kept: list[IntelWord], incoming: IntelWord) -> bool:
    """Whether the incoming word starts before the last kept one: a new window re-decoding."""
    return bool(kept) and kept[-1].start > incoming.start


def _repeats_just_before(kept: list[IntelWord], incoming: IntelWord) -> bool:
    """Whether the last kept word is the incoming word's first attempt, a few steps earlier."""
    if not kept or kept[-1].start < incoming.start - REDECODE_TOLERANCE_SEC:
        return False
    return _letters(kept[-1].word) == _letters(incoming.word)


#: How much of a word's letters must line up with one segment's text for the word to belong
#: there. The same half that settles which segment a word spanning two belongs to also keeps
#: out a word that only shares a letter or two with the text: on Cars (2006), a hallucinated
#: "on me doll Shaboom" loop that is in no segment's text otherwise left "Shaboom" in the next
#: segment on one shared letter.
LETTER_MATCH_SHARE = 0.5


def attach_words(segments: list[Any], words: list[IntelWord]) -> list[list[IntelWord]]:
    """Each segment's words, matched by text; overlap only for a word with no letters.

    The words and the segments come from the same decoded tokens, so their letters line up
    in order, and aligning the two letter sequences puts every word where the decoder did.
    Timing alone could not: segment boundaries come from timestamp tokens and word times from
    DTW, and on a real film (Cars, Arc A380) a third of segments lost a boundary word to their
    neighbour when words went to the segment they overlapped most.

    The alignment is per word, not all or nothing. Where the two sides differ (a segment whose
    text has words OpenVINO gave no timings for, or a hallucinated loop in the words that no
    segment contains), only the words there are affected: each word goes to the segment most
    of its letters land in, and a word too little of which lines up with any text is dropped.
    Deciding for a whole generate() call at once sent a 300-second chunk to overlap over one
    missing word, which on Cars was 184 of the 194 segments still mismatched.
    """
    if not segments:
        return []
    targets = [_target_segment(segments, w, v) for w, v in zip(words, _letter_votes(segments, words))]
    dropped = targets.count(None)
    if dropped:
        logger.debug("[Intel] Dropped %d word(s) whose text is in no segment.", dropped)
    return _fill(len(segments), words, targets)


def _fill(count: int, words: list[IntelWord], targets: list[Optional[int]]) -> list[list[IntelWord]]:
    """Put each word in its target segment's bucket, leaving out the words with none."""
    buckets: list[list[IntelWord]] = [[] for _ in range(count)]
    for word, target in zip(words, targets):
        if target is not None:
            buckets[target].append(word)
    return buckets


def _letters(text: str) -> str:
    """Text reduced to what both sides certainly share: letters and digits, case folded."""
    return "".join(ch for ch in text.casefold() if ch.isalnum())


def _letter_votes(segments: list[Any], words: list[IntelWord]) -> list[Counter[int]]:
    """For each word, how many of its letters line up with each segment's text."""
    word_letters = [_letters(w.word) for w in words]
    segment_letters = [_letters(seg.text) for seg in segments]
    matcher = difflib.SequenceMatcher(None, "".join(word_letters), "".join(segment_letters), autojunk=False)
    return _count_votes(matcher.get_matching_blocks(), _owners(word_letters), _owners(segment_letters), len(words))


def _owners(pieces: list[str]) -> list[int]:
    """For each letter of the pieces joined together, the index of the piece it came from."""
    return [index for index, piece in enumerate(pieces) for _ in piece]


def _count_votes(blocks: list[Any], word_of: list[int], segment_of: list[int], count: int) -> list[Counter[int]]:
    votes: list[Counter[int]] = [Counter() for _ in range(count)]
    for block in blocks:
        for k in range(block.size):
            votes[word_of[block.a + k]][segment_of[block.b + k]] += 1
    return votes


def _target_segment(segments: list[Any], word: IntelWord, votes: Counter[int]) -> Optional[int]:
    """The segment most of the word's letters land in, or None when too few line up anywhere.

    A word with no letters at all (a lone "-" or "...") has no text to match, so it goes to
    the segment it overlaps most instead. On a tie, the earlier segment wins.
    """
    letters = len(_letters(word.word))
    if not letters:
        return _best_segment(segments, word)
    if not votes:
        return None
    segment, count = max(votes.items(), key=lambda item: (item[1], -item[0]))
    return segment if count >= letters * LETTER_MATCH_SHARE else None


def _best_segment(segments: list[Any], word: IntelWord) -> int:
    """The segment the word overlaps most; for a word in a gap, the nearest one.

    A word that overlaps nothing has a negative overlap with every segment, the least
    negative being the nearest one, so it still lands beside its neighbours.
    """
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


# --- segments whose words are somewhere else entirely -------------------------------------

#: How far outside its segment a word may sit before it no longer says when that segment was
#: spoken. Checked on Cars (2006) on an Arc A380 against the film's human-made subtitle: of
#: the words more than 2 s outside their segment, 95 of 112 were in segments whose text the
#: subtitle does not contain, Whisper hallucinations such as a lone "you" every 30 s of
#: silence, whose words DTW lays over unrelated speech nearby. Between 0.5 and 2 s most were
#: real speech, often in a 2.00 s segment cut at a window edge whose own times were the wrong
#: ones, so those words are kept.
FAR_OUTSIDE_SEC = 2.0


def drop_far_segments(segments: list[Any], buckets: list[list[IntelWord]]) -> None:
    """Take the words off a segment when most of them sit more than FAR_OUTSIDE_SEC outside it.

    Runs after the word rules, on the times a client would get. The segment keeps its text
    and times and is returned like a segment of a plain request. A segment with only a word
    or two far out keeps all of its words.
    """
    for index, (segment, words) in enumerate(zip(segments, buckets)):
        if _mostly_far(segment, words):
            buckets[index] = []


def _mostly_far(segment: Any, words: list[IntelWord]) -> bool:
    far = sum(1 for w in words if _outside_by(segment, w) > FAR_OUTSIDE_SEC)
    return bool(words) and far * 2 >= len(words)


def _outside_by(segment: Any, word: IntelWord) -> float:
    """How far the word reaches outside the segment, before its start or after its end."""
    return max(segment.start - word.start, word.end - _segment_end(segment))


def _source_end(end: float, offset: float, chunk_end: float | None) -> float:
    """Keep GenAI's open end through word attachment, then close it on the source timeline."""
    return chunk_end if end < 0 and chunk_end is not None else end + offset


def on_timeline(segments: list[Any], words: list[IntelWord], offset: float, *, chunk_end: float | None = None) -> Iterator[SegmentWrapper]:
    """The chunk's segments moved onto the file's timeline, each carrying its words."""
    buckets = attach_words(segments, words)
    apply_whisper_word_rules(segments, buckets)
    drop_far_segments(segments, buckets)
    for segment, seg_words in zip(segments, buckets):
        yield SegmentWrapper(
            start=segment.start + offset,
            end=_source_end(segment.end, offset, chunk_end),
            text=segment.text,
            words=[replace(w, start=w.start + offset, end=w.end + offset) for w in seg_words] or None,
        )
