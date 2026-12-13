"""Word-level timestamps on INTEL-WHISPER (OpenVINO GenAI).

OpenVINO GenAI only returns word timings from a pipeline built with the ``word_timestamps``
property, returns them as one flat list beside the segments, and repeats the words of a
segment it abandoned at a 30-second window edge. These tests pin how intel_words turns that
into the ``words`` list every other engine already puts on its segments.
"""

import importlib
import json
import logging
import sys
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest

from modules.core import config_intel
from modules.inference.engines import intel_words
from modules.inference.engines.intel_words import IntelWord
from modules.inference.runtime import model_segment_processing


def _seg(start, end, text="x"):
    """A segment as _parse_response builds it."""
    return SimpleNamespace(start=start, end=end, text=text)


def _ov_word(start, end, word):
    """A WhisperWordTiming as the binding exposes it."""
    return SimpleNamespace(start_ts=start, end_ts=end, word=word, token_ids=[1])


def _only(segments):
    """The single SegmentWrapper a one-segment chunk produces."""
    produced = list(segments)
    assert len(produced) == 1
    return produced[0]


def _word(start, end, word=" w"):
    """A word as intel_words produces it."""
    return IntelWord(start=start, end=end, word=word)


@pytest.fixture(name="model_dir")
def fixture_model_dir(tmp_path):
    """A model directory whose generation_config.json the test writes."""

    def write(payload):
        """Write ``payload`` as the model's generation_config.json and return the directory."""
        (tmp_path / "generation_config.json").write_text(json.dumps(payload), encoding="utf-8")
        return str(tmp_path)

    return write


@pytest.fixture(autouse=True)
def reset_warning(monkeypatch):
    """Let each test see the once-only warning afresh."""
    monkeypatch.setattr(intel_words, "_WARNED_UNAVAILABLE", [])


class TestConfigFlag:
    """Intel word timings: config flag."""

    def test_off_by_default(self, monkeypatch):
        """Off by default."""
        monkeypatch.delenv("INTEL_WORD_TIMESTAMPS", raising=False)
        assert importlib.reload(config_intel).INTEL_WORD_TIMESTAMPS is False

    @pytest.mark.parametrize("raw", ["true", "1", "yes", " TRUE "])
    def test_truthy_values_turn_it_on(self, monkeypatch, raw):
        """Truthy values turn it on."""
        monkeypatch.setenv("INTEL_WORD_TIMESTAMPS", raw)
        try:
            assert importlib.reload(config_intel).INTEL_WORD_TIMESTAMPS is True
        finally:
            monkeypatch.delenv("INTEL_WORD_TIMESTAMPS")
            importlib.reload(config_intel)


class TestAlignmentHeads:
    """Intel word timings: alignment heads."""

    def test_present(self, model_dir):
        """The OpenVINO Hub large-v3 export ships its heads."""
        assert intel_words.has_alignment_heads(model_dir({"alignment_heads": [[7, 0], [10, 17]]}))

    def test_empty_list_is_absent(self, model_dir):
        """Empty list is absent."""
        assert not intel_words.has_alignment_heads(model_dir({"alignment_heads": []}))

    def test_missing_key(self, model_dir):
        """Missing key."""
        assert not intel_words.has_alignment_heads(model_dir({"eos_token_id": 50257}))

    def test_not_an_object(self, model_dir):
        """Not an object."""
        assert not intel_words.has_alignment_heads(model_dir([1, 2]))

    def test_missing_file(self, tmp_path):
        """Missing file."""
        assert not intel_words.has_alignment_heads(str(tmp_path))

    def test_unreadable_json(self, tmp_path):
        """Unreadable json."""
        (tmp_path / "generation_config.json").write_text("{not json", encoding="utf-8")
        assert not intel_words.has_alignment_heads(str(tmp_path))


class TestPipelineProperties:
    """Intel word timings: pipeline properties."""

    def test_off_asks_for_nothing(self, monkeypatch, model_dir):
        """Off asks for nothing."""
        monkeypatch.setattr(config_intel, "INTEL_WORD_TIMESTAMPS", False)
        assert not intel_words.pipeline_properties(model_dir({"alignment_heads": [[1, 2]]}))

    def test_on_with_heads(self, monkeypatch, model_dir):
        """On with heads."""
        monkeypatch.setattr(config_intel, "INTEL_WORD_TIMESTAMPS", True)
        assert intel_words.pipeline_properties(model_dir({"alignment_heads": [[1, 2]]})) == {"word_timestamps": True}

    def test_on_without_heads_says_why(self, monkeypatch, model_dir, caplog):
        """On without heads says why."""
        monkeypatch.setattr(config_intel, "INTEL_WORD_TIMESTAMPS", True)
        with caplog.at_level(logging.ERROR):
            assert not intel_words.pipeline_properties(model_dir({}))
        assert "alignment_heads" in caplog.text


class TestBuildPipeline:
    """Intel word timings: build pipeline."""

    def test_off_builds_exactly_as_before(self, monkeypatch):
        """Off builds exactly as before."""
        monkeypatch.setattr(config_intel, "INTEL_WORD_TIMESTAMPS", False)
        ov_genai = mock.MagicMock()
        intel_words.build_pipeline(ov_genai, "/m", "GPU")
        ov_genai.WhisperPipeline.assert_called_once_with("/m", "GPU")

    def test_on_passes_the_constructor_property(self, monkeypatch, model_dir):
        """On passes the constructor property."""
        monkeypatch.setattr(config_intel, "INTEL_WORD_TIMESTAMPS", True)
        path = model_dir({"alignment_heads": [[1, 2]]})
        ov_genai = mock.MagicMock()
        pipeline = intel_words.build_pipeline(ov_genai, path, "GPU")
        ov_genai.WhisperPipeline.assert_called_once_with(path, "GPU", word_timestamps=True)
        assert pipeline is ov_genai.WhisperPipeline.return_value

    def test_a_device_that_cannot_build_it_still_gets_an_engine(self, monkeypatch, model_dir, caplog):
        """A device that cannot build it still gets an engine."""
        monkeypatch.setattr(config_intel, "INTEL_WORD_TIMESTAMPS", True)
        path = model_dir({"alignment_heads": [[1, 2]]})
        ov_genai = mock.MagicMock()
        plain = mock.MagicMock()
        ov_genai.WhisperPipeline.side_effect = [RuntimeError("decomposition failed"), plain]
        with caplog.at_level(logging.ERROR):
            assert intel_words.build_pipeline(ov_genai, path, "NPU") is plain
        assert ov_genai.WhisperPipeline.call_args_list == [
            mock.call(path, "NPU", word_timestamps=True),
            mock.call(path, "NPU"),
        ]
        assert "word-timestamp pipeline" in caplog.text

    def test_a_plain_build_failure_still_raises(self, monkeypatch, model_dir):
        """The engine's corrupted-model recovery must still see the original error."""
        monkeypatch.setattr(config_intel, "INTEL_WORD_TIMESTAMPS", True)
        path = model_dir({"alignment_heads": [[1, 2]]})
        ov_genai = mock.MagicMock()
        ov_genai.WhisperPipeline.side_effect = RuntimeError("Invalid model format")
        with pytest.raises(RuntimeError, match="Invalid model format"):
            intel_words.build_pipeline(ov_genai, path, "GPU")


class TestApplyWordTimestamps:
    """Intel word timings: apply word timestamps."""

    def test_requested_on_a_capable_pipeline(self):
        """Requested on a capable pipeline."""
        cfg = SimpleNamespace(word_timestamps=True)
        intel_words.apply_word_timestamps(cfg, True)
        assert cfg.word_timestamps is True

    def test_not_requested_skips_the_dtw_pass(self):
        """Not requested skips the dtw pass."""
        cfg = SimpleNamespace(word_timestamps=True)
        intel_words.apply_word_timestamps(cfg, False)
        assert cfg.word_timestamps is False

    def test_none_counts_as_not_requested(self):
        """None counts as not requested."""
        cfg = SimpleNamespace(word_timestamps=True)
        intel_words.apply_word_timestamps(cfg, None)
        assert cfg.word_timestamps is False

    def test_requested_on_an_incapable_pipeline_warns_once(self, caplog):
        """Requested on an incapable pipeline warns once."""
        with caplog.at_level(logging.WARNING):
            for _ in range(3):
                cfg = SimpleNamespace(word_timestamps=False)
                intel_words.apply_word_timestamps(cfg, True)
                assert cfg.word_timestamps is False
        assert caplog.text.count("INTEL_WORD_TIMESTAMPS=true") == 1

    def test_a_config_without_the_field_is_not_capable(self):
        """A config without the field is not capable."""
        cfg = SimpleNamespace()
        intel_words.apply_word_timestamps(cfg, True)
        assert cfg.word_timestamps is False

    def test_a_mock_attribute_is_not_mistaken_for_true(self):
        """A mock attribute is not mistaken for true."""
        cfg = mock.MagicMock()
        intel_words.apply_word_timestamps(cfg, True)
        assert cfg.word_timestamps is False


class TestWordsFromResult:
    """Intel word timings: words from result."""

    def test_no_words(self):
        """A result without a word list, or a mock, yields no words."""
        assert not intel_words.words_from_result(SimpleNamespace(words=None))
        assert not intel_words.words_from_result(SimpleNamespace())
        assert not intel_words.words_from_result(mock.MagicMock())

    def test_converts_the_binding_shape(self, monkeypatch):
        """start_ts/end_ts/word become start/end/word, both times INTEL_WORD_LEAD_SEC later."""
        monkeypatch.setattr(config_intel, "INTEL_WORD_LEAD_SEC", 0.25)
        result = SimpleNamespace(words=[_ov_word(0.5, 0.9, " Hello"), _ov_word(1.0, 1.4, " there.")])
        words = intel_words.words_from_result(result)
        assert [w.word for w in words] == [" Hello", " there."]
        assert [t for w in words for t in (w.start, w.end)] == pytest.approx([0.75, 1.15, 1.25, 1.65])

    def test_a_lead_of_zero_leaves_the_times_alone(self, monkeypatch):
        """INTEL_WORD_LEAD_SEC=0 turns the correction off."""
        monkeypatch.setattr(config_intel, "INTEL_WORD_LEAD_SEC", 0.0)
        result = SimpleNamespace(words=[_ov_word(0.5, 0.9, " Hello")])
        assert intel_words.words_from_result(result) == [_word(0.5, 0.9, " Hello")]

    def test_a_word_near_the_end_of_the_audio_moves_only_as_far_as_it(self, monkeypatch):
        """A word within the lead of the chunk's end stops at that end and keeps its length."""
        monkeypatch.setattr(config_intel, "INTEL_WORD_LEAD_SEC", 0.17)
        result = SimpleNamespace(words=[_ov_word(29.5, 29.8, " almost"), _ov_word(29.9, 29.95, " done.")])
        words = intel_words.words_from_result(result, ends=(30.0,))
        assert [t for w in words for t in (w.start, w.end)] == pytest.approx([29.67, 29.97, 29.95, 30.0])

    def test_each_word_stops_at_the_end_of_its_own_audio(self, monkeypatch):
        """With several ends, each word stops at the first end after its start; later words move fully."""
        monkeypatch.setattr(config_intel, "INTEL_WORD_LEAD_SEC", 0.17)
        result = SimpleNamespace(words=[_ov_word(9.8, 9.95, " tail"), _ov_word(10.5, 10.8, " next")])
        words = intel_words.words_from_result(result, ends=(10.0, 30.0))
        assert [t for w in words for t in (w.start, w.end)] == pytest.approx([9.85, 10.0, 10.67, 10.97])

    def test_a_word_already_past_its_end_is_not_moved(self, monkeypatch):
        """A decoded end beyond the audio's end gets no shift, never a backward one."""
        monkeypatch.setattr(config_intel, "INTEL_WORD_LEAD_SEC", 0.17)
        result = SimpleNamespace(words=[_ov_word(9.9, 10.2, " over")])
        assert intel_words.words_from_result(result, ends=(10.0,)) == [_word(9.9, 10.2, " over")]

    def test_the_shift_leaves_redecode_detection_alone(self):
        """Every word moves by the same amount, so a re-decoded tail is still found and dropped."""
        words = [_ov_word(0.0, 0.3, " a"), _ov_word(0.4, 0.7, " b"), _ov_word(0.38, 0.7, " b"), _ov_word(0.8, 1.0, " c")]
        result = SimpleNamespace(words=words)
        assert [w.word for w in intel_words.words_from_result(result)] == [" a", " b", " c"]


class TestDropRedecodedTails:
    """Intel word timings: drop redecoded tails."""

    def test_ordered_words_are_untouched(self):
        """Ordered words are untouched."""
        words = [_word(0.0, 0.3), _word(0.3, 0.6), _word(0.6, 0.6), _word(0.6, 0.9)]
        assert intel_words.drop_redecoded_tails(words) == words

    def test_the_abandoned_tail_gives_way_to_the_redecode(self):
        """The abandoned tail gives way to the redecode."""
        kept = _word(26.0, 26.4, " kept")
        tail = [_word(27.2, 27.6, " tail"), _word(28.0, 28.5, " end")]
        redecoded = [_word(27.3, 27.7, " tail"), _word(28.1, 28.6, " end"), _word(29.0, 29.4, " more")]
        assert intel_words.drop_redecoded_tails([kept, *tail, *redecoded]) == [kept, *redecoded]

    def test_a_word_just_before_the_redecode_point_survives(self):
        """A word just before the redecode point survives."""
        before = _word(26.9, 27.0, " before")
        tail = _word(27.6, 28.0, " tail")
        redecoded = _word(27.4, 27.8, " tail")
        assert intel_words.drop_redecoded_tails([before, tail, redecoded]) == [before, redecoded]


def _spoken(text, start, step=0.3):
    """Words for ``text``, one every ``step`` seconds from ``start``."""
    return [_word(start + i * step, start + (i + 1) * step, f" {w}") for i, w in enumerate(text.split())]


def _texts(buckets):
    """Each bucket's words as one string, to compare with segment text."""
    return [" ".join(w.word.strip() for w in bucket) for bucket in buckets]


class TestAttachWords:
    """Words with no letters, the only ones placed by time."""

    def test_each_word_goes_where_it_overlaps_most(self):
        """Each word goes where it overlaps most."""
        segments = [_seg(0.0, 2.0, " ..."), _seg(2.0, 4.0, " ...")]
        a, b, c = _word(0.1, 0.5, " -"), _word(1.8, 2.4, " -"), _word(2.5, 3.0, " -")
        assert intel_words.attach_words(segments, [a, b, c]) == [[a], [b, c]]

    def test_a_word_in_a_gap_goes_to_the_nearest_segment(self):
        """A word in a gap goes to the nearest segment."""
        segments = [_seg(0.0, 1.0, " ..."), _seg(5.0, 6.0, " ...")]
        near_first, near_second = _word(1.2, 1.4, " -"), _word(4.6, 4.9, " -")
        assert intel_words.attach_words(segments, [near_first, near_second]) == [[near_first], [near_second]]

    def test_an_unclosed_segment_is_open_ended(self):
        """An unclosed segment is open ended."""
        segments = [_seg(0.0, 1.0, " ..."), _seg(1.0, -1.0, " ...")]
        late = _word(8.0, 8.5, " %")
        assert intel_words.attach_words(segments, [late]) == [[], [late]]

    def test_no_segments_means_no_buckets(self):
        """No segments means no buckets."""
        assert intel_words.attach_words([], [_word(0.0, 1.0)]) == []


class TestAttachWordsByText:
    """Words go where the decoder put them, by text, whatever DTW says about time."""

    def test_a_boundary_word_stays_in_its_own_segment(self):
        """The Cars probe: DTW put "South." across the boundary, mostly in the next segment."""
        segments = [_seg(85.5, 87.24, " I was born in the South."), _seg(87.24, 88.76, " Sometimes I had to.")]
        words = [
            _word(85.38, 86.06, " I"),
            _word(86.06, 86.38, " was"),
            _word(86.38, 86.68, " born"),
            _word(86.68, 86.96, " in"),
            _word(86.96, 87.10, " the"),
            _word(87.10, 87.44, " South."),
            _word(87.44, 88.04, " Sometimes"),
            _word(88.04, 88.42, " I"),
            _word(88.42, 88.70, " had"),
            _word(88.70, 88.78, " to."),
        ]
        first, second = intel_words.attach_words(segments, words)
        assert [w.word for w in first] == [" I", " was", " born", " in", " the", " South."]
        assert [w.word for w in second] == [" Sometimes", " I", " had", " to."]

    def test_punctuation_and_case_do_not_matter(self):
        """Only letters and digits are compared."""
        segments = [_seg(0.0, 1.0, " Hey, Lightning!"), _seg(1.0, 2.0, "You ready?")]
        words = [_word(0.1, 0.3, " hey"), _word(0.3, 0.9, " LIGHTNING"), _word(1.1, 1.3, " you"), _word(1.3, 1.6, " ready")]
        assert [len(b) for b in intel_words.attach_words(segments, words)] == [2, 2]

    def test_a_word_token_spanning_two_segments_goes_where_most_of_it_is(self):
        """Cars 2053 s: OpenVINO returned "begins......you" as one token across two segments."""
        segments = [_seg(0.0, 2.3, " the road begins..."), _seg(3.0, 5.7, " ...you finish down there")]
        words = [*_spoken("the road", 0.0), _word(0.6, 1.2, " begins......you"), *_spoken("finish down there", 3.1)]
        first, second = intel_words.attach_words(segments, words)
        # "begins" is six of its nine letters, so the token stays with the first segment.
        assert _texts([first, second]) == ["the road begins......you", "finish down there"]

    def test_a_word_split_by_a_segment_boundary_goes_to_the_larger_part(self):
        """Two letters in one segment and three in the next: the next one has most of it."""
        segments = [_seg(0.0, 1.0, " so"), _seg(1.0, 2.0, "uth now")]
        words = [_word(0.2, 1.2, " south"), _word(1.3, 1.6, " now")]
        assert intel_words.attach_words(segments, words) == [[], words]

    def test_a_segment_with_no_letters_gets_no_words(self):
        """A segment of punctuation alone has nothing to fill."""
        segments = [_seg(0.0, 1.0, " Hi"), _seg(1.0, 1.5, " ..."), _seg(1.5, 2.0, " there")]
        words = [_word(0.1, 0.5, " Hi"), _word(1.6, 1.9, " there")]
        assert [len(b) for b in intel_words.attach_words(segments, words)] == [1, 0, 1]

    def test_an_extra_duplicate_word_is_dropped_and_its_neighbours_stay_put(self):
        """A word the segments do not repeat lines up with nothing; the rest still match."""
        segments = [_seg(0.0, 1.0, " You"), _seg(14.0, 16.0, " Waiting to race")]
        words = [_word(0.0, 0.4, " You"), _word(0.6, 1.0, " Waiting"), *_spoken("Waiting to race", 14.0)]
        first, second = intel_words.attach_words(segments, words)
        assert _texts([first, second]) == ["You", "Waiting to race"]
        # The longest run of matching letters is "Waiting to race", so the copy kept is the one
        # spoken with it, at 14 s, not the stray one beside "You".
        assert second[0].start == 14.0

    def test_a_missing_word_leaves_only_its_own_segment_short(self):
        """Cars 634 s: no timings for "Dinoco blue"; every other segment still gets exactly its words."""
        segments = [
            _seg(0.0, 2.0, " Piston cup? It's mine dude."),
            _seg(2.0, 4.0, " How do I look in Dinoco blue?"),
            _seg(4.0, 6.0, " In your dreams, Thunder."),
        ]
        spoken = ["Piston cup? It's mine dude.", "How do I look in", "In your dreams, Thunder."]
        words = [*_spoken(spoken[0], 0.0), *_spoken(spoken[1], 2.0), *_spoken(spoken[2], 4.0)]
        assert _texts(intel_words.attach_words(segments, words)) == spoken

    def test_a_hallucinated_loop_in_the_words_is_dropped(self):
        """Cars 5169 s: "on me doll Shaboom and" five times over, in no segment's text."""
        segments = [_seg(0.0, 2.0, " I remember when Stanley asked."), _seg(12.0, 14.0, " May I have this cruise?")]
        loop = _spoken("on me doll Shaboom and " * 5, 3.0, step=0.1)
        words = [*_spoken("I remember when Stanley asked.", 0.0), *loop, *_spoken("I have this cruise?", 12.2)]
        first, second = intel_words.attach_words(segments, words)
        assert _texts([first, second]) == ["I remember when Stanley asked.", "I have this cruise?"]

    def test_a_word_sharing_only_a_letter_with_the_text_is_dropped(self):
        """Fewer than half its letters line up with any segment: not that segment's word."""
        segments = [_seg(0.0, 2.0, " May I have this cruise?")]
        words = [_word(0.0, 0.5, " Shaboom"), *_spoken("I have this cruise?", 0.5)]
        assert _texts(intel_words.attach_words(segments, words)) == ["I have this cruise?"]

    def test_a_chunk_where_only_one_segment_differs_keeps_every_other_segment_exact(self):
        """The old all-or-nothing check sent this whole chunk to overlap, shifting every boundary word."""
        texts = ["You didn't have a crew chief out there", "Cory, there's a lot more to racing", "What's the entertainment in that?"]
        segments = [
            _seg(0.0, 2.0, f" {texts[0]}"),
            _seg(2.5, 5.0, " Hold on, look at this."),
            _seg(5.0, 7.0, f" {texts[1]}"),
            _seg(7.0, 9.0, f" {texts[2]}"),
        ]
        # DTW puts each segment's first word 0.4 s early, inside the segment before it.
        words = [*_spoken(texts[0], 0.0), *_spoken("Hold on, look", 2.1), *_spoken(texts[1], 4.6), *_spoken(texts[2], 6.6)]
        buckets = intel_words.attach_words(segments, words)
        assert _texts(buckets) == [texts[0], "Hold on, look", texts[1], texts[2]]

    def test_dropped_words_are_logged_at_debug(self, caplog):
        """A word in no segment's text is dropped with a debug line, never silently."""
        with caplog.at_level(logging.DEBUG):
            intel_words.attach_words([_seg(0.0, 1.0, " Hello")], [_word(0.1, 0.5, " Hello"), _word(0.6, 0.9, " zzz")])
        assert "Dropped 1 word(s)" in caplog.text


class TestDropFarSegments:
    """A segment whose words are mostly somewhere else entirely gets none."""

    def test_a_far_off_segments_words_go_and_a_near_ones_stay(self):
        """Cars 4064 s: "Yes!" at 4064 in the subtitle, its word DTW-placed 27 s later."""
        segments = [_seg(0.0, 2.9, " Yes!"), _seg(3.0, 5.0, " Of course, Mater.")]
        # The second segment's first word starts 0.6 s early: outside, but well within 2 s.
        buckets = [[_word(29.4, 29.9, " Yes!")], [_word(2.4, 3.2, " Of"), *_spoken("course, Mater.", 3.2)]]
        intel_words.drop_far_segments(segments, buckets)
        assert buckets[0] == []
        assert _texts([buckets[1]]) == ["Of course, Mater."]

    def test_one_far_word_among_many_keeps_the_segment(self):
        """Only when most of a segment's words are far out does it lose them."""
        segments = [_seg(10.0, 13.0, " what may turn out to be")]
        buckets = [[_word(-3.0, -2.5, " ."), *_spoken("what may turn out to be", 10.0)]]
        intel_words.drop_far_segments(segments, buckets)
        assert len(buckets[0]) == 7

    def test_half_far_is_enough(self):
        """Exactly half far out counts as mostly."""
        segments = [_seg(0.0, 1.0, " a b")]
        buckets = [[_word(0.1, 0.4, " a"), _word(4.0, 4.3, " b")]]
        intel_words.drop_far_segments(segments, buckets)
        assert buckets == [[]]

    def test_the_limit_itself_is_not_far(self):
        """FAR_OUTSIDE_SEC out is still near; past it is far."""
        segments = [_seg(10.0, 11.0, " a"), _seg(20.0, 21.0, " b")]
        limit = intel_words.FAR_OUTSIDE_SEC
        buckets = [[_word(10.0 - limit, 10.5, " a")], [_word(20.5, 21.0 + limit + 0.01, " b")]]
        intel_words.drop_far_segments(segments, buckets)
        assert [len(b) for b in buckets] == [1, 0]

    def test_an_unclosed_segment_is_open_ended(self):
        """OpenVINO's end -1.0 means open, so a late word is not far out."""
        buckets = [[_word(30.0, 30.5, " a")]]
        intel_words.drop_far_segments([_seg(0.0, -1.0, " a")], buckets)
        assert len(buckets[0]) == 1

    def test_on_timeline_returns_a_far_off_segment_like_a_plain_one(self):
        """The segment keeps its text and times; its words are None, as on a plain request."""
        produced = list(intel_words.on_timeline([_seg(0.0, 0.5, " you")], [_word(28.0, 28.5, " you")], 100.0))
        assert [(s.start, s.end, s.text, s.words) for s in produced] == [(100.0, 100.5, " you", None)]


class TestWhisperWordRules:
    """faster-whisper's adjustments after DTW, which OpenVINO GenAI leaves out."""

    def test_a_first_word_stretched_over_a_pause_is_cut_back(self):
        """The Cars probe: "Okay," started at the 30 s segment start and ran 8.5 s to the speech."""
        segments = [_seg(0.0, 0.62, " you"), _seg(30.0, 40.1, " Okay, here we go.")]
        buckets = [
            [_word(0.0, 0.2, " you")],
            [_word(30.0, 38.54, " Okay,"), _word(38.76, 39.58, " here"), _word(39.58, 39.76, " we"), _word(39.76, 39.94, " go.")],
        ]
        intel_words.apply_whisper_word_rules(segments, buckets)
        okay, here = buckets[1][0], buckets[1][1]
        # Median word 0.2 s, so 0.4 s at most. "here" was stretched too, so the two split
        # at here.end - 0.4, and "Okay," keeps 0.4 s before that. Parakeet: 38.40 to 39.12.
        assert okay.end == here.start == pytest.approx(39.18)
        assert okay.start == pytest.approx(38.78)

    def test_a_stretched_second_word_shares_the_cut(self):
        """When the second word is also too long, the two split at the boundary faster-whisper picks."""
        segments = [_seg(0.0, 0.3, " a"), _seg(5.0, 9.0, " b c d")]
        buckets = [
            [_word(0.0, 0.2, " a")],
            [_word(5.0, 5.2, " b"), _word(5.2, 8.0, " c"), _word(8.0, 8.2, " d")],
        ]
        intel_words.apply_whisper_word_rules(segments, buckets)
        first, second = buckets[1][0], buckets[1][1]
        assert first.end == second.start == pytest.approx(8.0 - 0.4)
        assert first.start == pytest.approx(8.0 - 0.8)

    def test_words_without_a_pause_are_left_alone(self):
        """Speech straight after speech is not a pause, however long the word."""
        segments = [_seg(0.0, 1.0, " a"), _seg(1.0, 2.0, " b")]
        buckets = [[_word(0.0, 0.9, " a")], [_word(0.9, 1.9, " b")]]
        intel_words.apply_whisper_word_rules(segments, buckets)
        assert (buckets[1][0].start, buckets[1][0].end) == (0.9, 1.9)

    def test_the_segment_wins_over_a_first_word_that_starts_well_before_it(self):
        """More than half a second early, the first word moves to the segment start or one median word before its end."""
        segments = [_seg(10.0, 12.0, " a b")]
        buckets = [[_word(9.0, 10.5, " a"), _word(10.5, 11.0, " b")]]
        intel_words.apply_whisper_word_rules(segments, buckets)
        # Median capped at 0.7 s: the pause rule leaves 10.5 - 1.4 = 9.1, then min(10.5 - 0.7, 10.0).
        assert buckets[0][0].start == pytest.approx(9.8)

    def test_the_segment_wins_over_a_last_word_that_ends_well_after_it(self):
        """More than half a second late, the last word ends at the segment end or one median word after its start."""
        segments = [_seg(0.0, 2.0, " a b")]
        buckets = [[_word(0.0, 0.5, " a"), _word(1.5, 3.0, " b")]]
        intel_words.apply_whisper_word_rules(segments, buckets)
        # max(1.5 + 0.7, 2.0)
        assert buckets[0][1].end == pytest.approx(2.2)

    def test_an_unclosed_segment_never_cuts_its_last_word(self):
        """OpenVINO's end -1.0 means open, not "ends before it started"."""
        segments = [_seg(0.0, -1.0, " a")]
        buckets = [[_word(0.0, 3.0, " a")]]
        intel_words.apply_whisper_word_rules(segments, buckets)
        assert buckets[0][0].end == 3.0

    def test_no_words_or_only_instant_words(self):
        """Nothing to measure, nothing changed."""
        buckets = [[_word(1.0, 1.0, " a")], []]
        intel_words.apply_whisper_word_rules([_seg(0.0, 2.0, " a"), _seg(2.0, 3.0, "")], buckets)
        assert (buckets[0][0].start, buckets[0][0].end) == (1.0, 1.0)

    def test_segment_times_are_never_changed(self):
        """A word request returns the same segments as a plain one."""
        segments = [_seg(0.0, 0.3, " a"), _seg(30.0, 40.0, " b c")]
        buckets = [[_word(0.0, 0.2, " a")], [_word(30.0, 38.0, " b"), _word(38.0, 38.2, " c")]]
        intel_words.apply_whisper_word_rules(segments, buckets)
        assert [(s.start, s.end) for s in segments] == [(0.0, 0.3), (30.0, 40.0)]


class TestOnTimeline:
    """Intel word timings: on timeline."""

    def test_segments_and_words_move_by_the_chunk_offset(self):
        """Segments and words move by the chunk offset."""
        segments = [_seg(0.0, 2.0, " Hi there.")]
        words = [_word(0.1, 0.4, " Hi"), _word(0.5, 0.9, " there.")]
        out = _only(intel_words.on_timeline(segments, words, 300.0))
        assert (out.start, out.end, out.text) == (300.0, 302.0, " Hi there.")
        assert [(w.start, w.end, w.word) for w in out.words] == [(300.1, 300.4, " Hi"), (300.5, 300.9, " there.")]

    def test_a_segment_without_words_carries_none(self):
        """A segment without words carries none."""
        out = _only(intel_words.on_timeline([_seg(1.0, 2.0)], [], 10.0))
        assert out.words is None
        assert "words" not in model_segment_processing._build_segment_dict(out)

    def test_the_api_shape_comes_out_of_segment_processing(self):
        """The api shape comes out of segment processing."""
        out = _only(intel_words.on_timeline([_seg(0.0, 1.0, " Hi")], [_word(0.2, 0.6, " Hi")], 5.0))
        seg = model_segment_processing._build_segment_dict(out)
        assert seg["words"] == [{"start": 5.2, "end": 5.6, "word": " Hi", "probability": 1.0}]


class TestIntelEngineWiring:
    """The engine end to end, with OpenVINO GenAI mocked."""

    @pytest.fixture(name="engine_module")
    def fixture_engine_module(self, monkeypatch):
        """intel_engine reloaded against a mocked openvino_genai."""
        genai = mock.MagicMock()
        monkeypatch.setitem(sys.modules, "openvino_genai", genai)
        module = importlib.reload(importlib.import_module("modules.inference.engines.intel_engine"))
        return module, genai

    def test_the_pipeline_is_built_for_words_when_enabled(self, monkeypatch, model_dir, engine_module):
        """The pipeline is built for words when enabled."""
        module, genai = engine_module
        monkeypatch.setattr(config_intel, "INTEL_WORD_TIMESTAMPS", True)
        path = model_dir({"alignment_heads": [[1, 2]]})
        module.IntelWhisperEngine(path, device="GPU")
        genai.WhisperPipeline.assert_called_once_with(path, "GPU", word_timestamps=True)

    def test_transcribe_returns_words_on_the_file_timeline(self, monkeypatch, engine_module):
        """Transcribe returns words on the file timeline."""
        module = engine_module[0]
        monkeypatch.setattr(module.config, "INTEL_ASR_CHUNK_DURATION", 300)
        engine = module.IntelWhisperEngine("/m", device="GPU")
        gen_config = SimpleNamespace(word_timestamps=True, lang_to_id={"<|en|>": 1}, task_to_id={"transcribe": 1})
        engine.pipeline = mock.MagicMock()
        engine.pipeline.get_generation_config.return_value = gen_config
        engine.pipeline.generate.return_value = SimpleNamespace(
            chunks=[SimpleNamespace(start_ts=0.0, end_ts=1.0, text=" Hi there.")],
            words=[_ov_word(0.1, 0.4, " Hi"), _ov_word(0.5, 0.8, " there.")],
            language="<|en|>",
        )
        monkeypatch.setattr(config_intel, "INTEL_WORD_LEAD_SEC", 0.17)
        with mock.patch("modules.inference.pipeline.vad.get_speech_timestamps", return_value=[]):
            segments, _ = engine.transcribe(np.zeros(16000, dtype=np.float32), language="en", word_timestamps=True)
            (seg,) = list(segments)
        assert gen_config.word_timestamps is True
        assert [w.word for w in seg.words] == [" Hi", " there."]
        assert [t for w in seg.words for t in (w.start, w.end)] == pytest.approx([0.27, 0.57, 0.67, 0.97])
        assert (seg.start, seg.end, seg.text) == (0.0, 1.0, " Hi there.")

    def test_a_plain_request_on_a_word_pipeline_skips_the_dtw_pass(self, engine_module):
        """A plain request on a word pipeline skips the dtw pass."""
        module = engine_module[0]
        engine = module.IntelWhisperEngine("/m", device="GPU")
        gen_config = SimpleNamespace(word_timestamps=True, lang_to_id={}, task_to_id={})
        engine.pipeline.get_generation_config.return_value = gen_config
        engine.prepare_gen_config("en", "transcribe")
        assert gen_config.word_timestamps is False

    def test_language_detection_never_runs_the_dtw_pass(self, engine_module):
        """Language detection never runs the dtw pass."""
        module = engine_module[0]
        engine = module.IntelWhisperEngine("/m", device="GPU")
        gen_config = SimpleNamespace(word_timestamps=True)
        engine.pipeline.get_generation_config.return_value = gen_config
        engine.pipeline.generate.return_value = SimpleNamespace(language="fr")
        assert engine.detect_language(np.zeros(16000, dtype=np.float32))[0] == "fr"
        assert gen_config.word_timestamps is False


class TestLeadMarker:
    """word_lead_corrected_sec: how much of the DTW lead an answer's words already carry."""

    def test_an_intel_answer_with_words_reports_the_lead_applied(self, monkeypatch):
        monkeypatch.setattr(config_intel, "INTEL_WORD_LEAD_SEC", 0.17)
        segments = [{"start": 0.0, "end": 1.0, "text": "a", "words": [{"start": 0.2, "end": 0.5, "word": " a"}]}]
        assert intel_words.lead_marker("INTEL-WHISPER", segments) == {"word_lead_corrected_sec": 0.17}

    def test_the_correction_switched_off_reports_zero(self, monkeypatch):
        """0 tells the client nothing was added, so it still corrects."""
        monkeypatch.setattr(config_intel, "INTEL_WORD_LEAD_SEC", 0.0)
        segments = [{"start": 0.0, "end": 1.0, "text": "a", "words": [{"start": 0.2, "end": 0.5, "word": " a"}]}]
        assert intel_words.lead_marker("INTEL-WHISPER", segments) == {"word_lead_corrected_sec": 0.0}

    def test_an_answer_without_words_has_no_marker(self):
        segments = [{"start": 0.0, "end": 1.0, "text": "a"}, {"start": 1.0, "end": 2.0, "text": "b", "words": []}]
        assert not intel_words.lead_marker("INTEL-WHISPER", segments)

    def test_another_engines_words_have_no_marker(self):
        """Only INTEL words were corrected; a faster-whisper answer says nothing."""
        segments = [{"start": 0.0, "end": 1.0, "text": "a", "words": [{"start": 0.2, "end": 0.5, "word": " a"}]}]
        assert not intel_words.lead_marker("FASTER-WHISPER", segments)
