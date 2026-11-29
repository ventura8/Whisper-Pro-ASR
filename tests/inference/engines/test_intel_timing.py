"""Tests for modules/inference/engines/intel_timing.py: padding, the mask, and segment-time correction."""

from argparse import Namespace
from dataclasses import dataclass
from unittest import mock

import numpy as np
import pytest

from modules.inference.engines import intel_timing
from modules.inference.engines.base import SegmentWrapper


@dataclass
class _Word:
    """Shaped like intel_words.IntelWord: a dataclass with start/end/word."""

    start: float
    end: float
    word: str


def _seg(start, end, text="line", words=None):
    return Namespace(start=start, end=end, text=text) if words is None else Namespace(start=start, end=end, text=text, words=words)


def _corrected(segments, unpadded):
    return list(intel_timing.correct_segments(iter(segments), unpadded))


SPEECH = [{"start": 2.0, "end": 4.0}, {"start": 10.0, "end": 12.0}]


class TestPadRegions:
    def test_far_apart_regions_get_the_full_pad_each_side(self):
        assert intel_timing.pad_regions(SPEECH, 500, 20.0) == [{"start": 1.5, "end": 4.5}, {"start": 9.5, "end": 12.5}]

    def test_a_gap_shorter_than_twice_the_pad_is_split_at_its_middle(self):
        """faster-whisper's rule: the two regions meet at the midpoint instead of overlapping."""
        close = [{"start": 2.0, "end": 4.0}, {"start": 4.6, "end": 6.0}]
        assert intel_timing.pad_regions(close, 500, 20.0) == [{"start": 1.5, "end": 4.3}, {"start": 4.3, "end": 6.5}]

    def test_the_pad_is_clamped_to_the_audio(self):
        edges = [{"start": 0.2, "end": 1.0}, {"start": 5.0, "end": 5.9}]
        assert intel_timing.pad_regions(edges, 500, 6.0) == [{"start": 0.0, "end": 1.5}, {"start": 4.5, "end": 6.0}]

    def test_no_regions_stay_no_regions(self):
        assert not intel_timing.pad_regions([], 500, 6.0)


class TestSpeechRegions:
    def test_with_the_setting_on_the_detector_runs_unpadded_and_the_pad_is_applied_here(self):
        detect = mock.Mock(return_value=[{"start": 2.0, "end": 4.0}])
        with mock.patch.object(intel_timing.config_intel_timing, "INTEL_SEGMENT_TIMING", True):
            unpadded, padded = intel_timing.speech_regions(detect, np.zeros(16000 * 8), threshold=0.5, min_silence_ms=500, pad_ms=500)
        detect.assert_called_once_with(mock.ANY, threshold=0.5, min_silence_duration_ms=500, speech_pad_ms=0)
        assert unpadded == [{"start": 2.0, "end": 4.0}]
        assert padded == [{"start": 1.5, "end": 4.5}]

    def test_with_the_setting_off_it_is_the_single_padded_call_it_always_was(self):
        detect = mock.Mock(return_value=[{"start": 1.5, "end": 4.5}])
        with mock.patch.object(intel_timing.config_intel_timing, "INTEL_SEGMENT_TIMING", False):
            unpadded, padded = intel_timing.speech_regions(detect, np.zeros(16000), threshold=0.4, min_silence_ms=300, pad_ms=500)
        detect.assert_called_once_with(mock.ANY, threshold=0.4, min_silence_duration_ms=300, speech_pad_ms=500)
        assert unpadded is None
        assert padded == [{"start": 1.5, "end": 4.5}]


class TestMaskAudio:
    def test_only_the_padded_speech_is_kept_and_the_input_is_not_mutated(self):
        audio = np.ones(32000, dtype=np.float32)
        masked = intel_timing.mask_audio(audio, [{"start": 0.5, "end": 1.0}])
        assert np.all(masked[:8000] == 0.0)
        assert np.all(masked[8000:16000] == 1.0)
        assert np.all(masked[16000:] == 0.0)
        assert np.all(audio == 1.0)


class TestIsGrid:
    @pytest.mark.parametrize(
        ("start", "end", "grid"), [(10.0, 12.0, True), (3.27, 4.27, True), (1.0, 1.5, False), (2.0, 2.62, False), (5.0, 7.03, False)]
    )
    def test_whole_second_durations_of_at_least_one_second_are_grid(self, start, end, grid):
        assert intel_timing.is_grid(_seg(start, end)) is grid


class TestStartsInSilence:
    def test_a_start_in_zeroed_silence_moves_to_the_next_speech_start_less_the_lead(self):
        (segment,) = _corrected([_seg(6.0, 11.5)], SPEECH)
        assert segment.start == pytest.approx(10.0 - intel_timing.START_LEAD_SEC)
        assert segment.end == 11.5

    def test_a_start_in_the_padding_after_speech_moves_too(self):
        (segment,) = _corrected([_seg(4.3, 11.2)], SPEECH)
        assert segment.start == pytest.approx(9.7)

    def test_a_start_just_before_speech_is_never_moved_earlier(self):
        (segment,) = _corrected([_seg(9.8, 11.0)], SPEECH)
        assert segment.start == 9.8

    def test_a_start_inside_speech_is_left_alone(self):
        original = _seg(2.5, 3.5)
        assert _corrected([original], SPEECH) == [original]

    def test_a_start_after_the_last_speech_is_left_alone(self):
        original = _seg(13.0, 14.0)
        assert _corrected([original], SPEECH) == [original]

    def test_a_move_that_would_leave_almost_nothing_is_not_made(self):
        """A segment lying wholly in silence (a hallucination) keeps its times."""
        original = _seg(6.0, 7.0)
        assert _corrected([original], SPEECH) == [original]

    def test_a_plain_segment_does_not_grow_a_words_field(self):
        (segment,) = _corrected([_seg(6.0, 11.5)], SPEECH)
        assert not hasattr(segment, "words")
        assert segment.text == "line"

    def test_a_dataclass_segment_keeps_its_type(self):
        (segment,) = _corrected([SegmentWrapper(start=6.0, end=11.5, text="line")], SPEECH)
        assert isinstance(segment, SegmentWrapper)
        assert segment.start == pytest.approx(9.7)


class TestWordsStayConsistent:
    def test_a_start_never_passes_its_first_word_and_that_word_is_clamped_to_it(self):
        words = [_Word(9.0, 9.5, " Hey"), _Word(10.0, 10.5, " there")]
        (segment,) = _corrected([_seg(6.0, 10.6, words=words)], SPEECH)
        assert segment.start == pytest.approx(9.45)
        assert segment.words[0] == _Word(9.45, 9.5, " Hey")
        assert segment.words[1] is words[1]

    def test_a_first_word_starting_before_the_corrected_start_is_clamped_to_it(self):
        words = [_Word(9.5, 9.9, " Hey")]
        (segment,) = _corrected([_seg(6.0, 10.6, words=words)], SPEECH)
        assert segment.start == pytest.approx(9.7)
        assert segment.words == [_Word(9.7, 9.9, " Hey")]

    def test_a_first_word_already_inside_the_corrected_segment_is_untouched(self):
        words = [_Word(10.1, 10.5, " Hey")]
        (segment,) = _corrected([_seg(6.0, 10.6, words=words)], SPEECH)
        assert segment.start == pytest.approx(9.7)
        assert segment.words == words


def _grid_run():
    """Two touching 2.00 s grid segments whose words sit later than their tiles."""
    first = _seg(10.0, 12.0, "one", [_Word(10.3, 10.8, " one"), _Word(11.0, 12.6, " more")])
    second = _seg(12.0, 14.0, "two", [_Word(12.9, 13.4, " two")])
    return first, second


class TestGridSegmentsWithWords:
    def test_edges_come_from_the_words_and_never_overlap(self):
        speech = [{"start": 10.0, "end": 14.0}]
        first, second = _corrected(list(_grid_run()), speech)
        assert (first.start, first.end) == (10.3, 12.6)
        assert (second.start, second.end) == (12.9, 14.0)
        assert first.end <= second.start

    def test_an_end_is_capped_at_the_next_segments_corrected_start(self):
        speech = [{"start": 10.0, "end": 14.0}]
        first, second = _grid_run()
        second.words = [_Word(12.4, 13.4, " two")]
        first_out, second_out = _corrected([first, second], speech)
        assert first_out.end == 12.4
        assert first_out.words[-1] == _Word(11.0, 12.4, " more")
        assert second_out.start == 12.4

    def test_a_last_word_past_an_end_held_at_the_next_start_is_clipped(self):
        """The end cannot move (the next segment starts at it), but its last word must not cross it."""
        speech = [{"start": 10.0, "end": 14.0}]
        first, _ = _grid_run()
        first_out, after = _corrected([first, _seg(12.0, 13.5, "after")], speech)
        assert first_out.end == 12.0
        assert first_out.words[-1] == _Word(11.0, 12.0, " more")
        assert first.words[-1] == _Word(11.0, 12.6, " more")
        assert after.start == 12.0

    def test_a_last_word_wholly_past_the_end_is_left_alone(self):
        """Clipping a word that starts after the end would only squash it to nothing, still outside."""
        speech = [{"start": 10.0, "end": 14.0}]
        stray = _Word(12.3, 12.6, " stray")
        first = _seg(10.0, 12.0, "one stray", [_Word(10.3, 11.0, " one"), stray])
        first_out, _ = _corrected([first, _seg(12.0, 13.5, "after")], speech)
        assert first_out.end == 12.0
        assert first_out.words[-1] is stray

    def test_an_end_is_never_shortened(self):
        speech = [{"start": 10.0, "end": 14.0}]
        segment = _seg(10.0, 12.0, "one", [_Word(10.2, 11.1, " one")])
        (out,) = _corrected([segment], speech)
        assert (out.start, out.end) == (10.2, 12.0)

    def test_a_start_from_words_never_reaches_back_past_the_segment_ahead(self):
        speech = [{"start": 8.0, "end": 14.0}]
        before = _seg(8.0, 10.4, "before")
        grid = _seg(10.0, 12.0, "one", [_Word(9.9, 10.8, " one")])
        _, out = _corrected([before, grid], speech)
        assert out.start == 10.4
        assert out.words[0].start == 10.4


class TestStream:
    def test_closing_the_corrected_stream_closes_the_decoders(self):
        closed = []

        def decoder():
            try:
                yield _seg(2.5, 3.5)
                yield _seg(10.5, 11.5)
            finally:
                closed.append(True)

        stream = intel_timing.correct_segments(decoder(), SPEECH)
        next(stream)
        stream.close()
        assert closed == [True]

    def test_segments_without_a_grid_and_words_are_not_held_back(self):
        """A plain segment is yielded before the decoder produces the next one."""
        produced = []

        def decoder():
            for seg in (_seg(2.5, 3.5, "a"), _seg(10.5, 11.5, "b")):
                produced.append(seg.text)
                yield seg

        stream = intel_timing.correct_segments(decoder(), SPEECH)
        assert next(stream).text == "a"
        assert produced == ["a"]

    def test_an_empty_stream_yields_nothing(self):
        assert not _corrected([], SPEECH)
