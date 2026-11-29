"""Arithmetic and checks for the INTEL_WORD_TIMESTAMPS benchmark (tests/real_audio/word_bench_metrics.py)."""

import json

from tests.real_audio import word_bench_metrics as wbm


def _w(start, end, word):
    """A word as the API returns it."""
    return {"start": start, "end": end, "word": word, "probability": 1.0}


def _payload(segments, inference=10.0, duration=100.0):
    """A /asr JSON response."""
    return {"segments": segments, "video_duration_sec": duration, "performance": {"inference_sec": inference}}


GOOD = [
    {"start": 0.0, "end": 1.0, "text": " Hello there.", "words": [_w(0.1, 0.4, " Hello"), _w(0.5, 0.9, " there.")]},
    {"start": 1.2, "end": 2.0, "text": " Bye.", "words": [_w(1.3, 1.6, " Bye.")]},
]


class TestWordChecks:
    """Sanity counts for a response with words."""

    def test_clean_words(self):
        """Nothing to flag."""
        assert wbm.word_checks(_payload(GOOD)) == {
            "segments": 2,
            "segments_with_words": 2,
            "words": 3,
            "outside_segment": 0,
            "backwards": 0,
            "text_mismatch": 0,
        }

    def test_misplaced_repeated_and_mismatched_words(self):
        """A word far outside its segment, time going backwards, and words that do not spell the text."""
        segments = [
            {"start": 0.0, "end": 1.0, "text": " One two.", "words": [_w(0.1, 0.4, " One"), _w(2.0, 2.4, " two.")]},
            {"start": 1.0, "end": 2.0, "text": " Three.", "words": [_w(1.2, 1.5, " Three"), _w(1.5, 1.8, " three.")]},
            {"start": 2.0, "end": 3.0, "text": " Promo"},
        ]
        checks = wbm.word_checks(_payload(segments))
        assert checks["segments_with_words"] == 2
        assert checks["outside_segment"] == 1
        assert checks["backwards"] == 1
        assert checks["text_mismatch"] == 1

    def test_mismatch_examples_are_kept_for_reading(self):
        """A word record carries the mismatched segments themselves, not only a count."""
        segments = [
            *GOOD,
            {"start": 2.0, "end": 3.0, "text": " South.", "words": [_w(2.1, 2.4, " Sometimes")]},
        ]
        record = wbm.request_record(wbm.WORDS, 0, _payload(segments), 1.0)
        assert record["mismatch_examples"] == [
            {"start": 2.0, "end": 3.0, "text": " South.", "words": [{"word": " Sometimes", "start": 2.1, "end": 2.4}]}
        ]

    def test_has_words(self):
        """Any word at all counts; none, or no segments, does not."""
        assert wbm.has_words(_payload(GOOD))
        assert not wbm.has_words(_payload([{"start": 0.0, "end": 1.0, "text": " Hi"}]))
        assert not wbm.has_words({})


class TestRecords:
    """One measured request."""

    def test_plain_record(self):
        """Timings come from the service, and the transcript is normalized."""
        record = wbm.request_record(wbm.PLAIN, 0, _payload(GOOD, inference=12.0, duration=120.0), 15.123)
        assert record["rtf"] == 0.1
        assert record["wall_sec"] == 15.12
        assert record["transcript"] == "hello there bye"
        assert "checks" not in record

    def test_word_record_carries_checks(self):
        """A word request is checked as well as timed."""
        assert wbm.request_record(wbm.WORDS, 0, _payload(GOOD), 1.0)["checks"]["words"] == 3

    def test_zero_duration_has_no_rtf(self):
        """No division by a zero duration."""
        assert wbm.request_record(wbm.PLAIN, 0, {"segments": []}, 1.0)["rtf"] is None


class TestDrift:
    """How much one transcript differs from another."""

    def test_identical(self):
        """No change, no drift."""
        assert wbm.token_drift(["a", "b", "c"], ["a", "b", "c"]) == 0.0

    def test_substitution_and_insertion(self):
        """Counted the way a word error rate counts them."""
        assert wbm.token_drift(["a", "b", "c", "d"], ["a", "x", "c", "d", "e"]) == 0.5

    def test_empty_reference(self):
        """Nothing to measure against."""
        assert wbm.token_drift([], ["a"]) is None


def _record(mode, inference, transcript="a b c d"):
    """A stored request record."""
    return {"mode": mode, "rep": 0, "inference_sec": inference, "rtf": inference / 100, "duration_sec": 100.0, "transcript": transcript}


def _report(words_enabled, records, key="k1"):
    """A stored run report."""
    meta = {"media": "movie.mkv", "audio_key": key, "words_enabled": words_enabled}
    return wbm.run_report(meta, records)


class TestReports:
    """One run, and two runs compared."""

    def test_summary_takes_the_median(self):
        """Repeats are summarized by their median."""
        summary = wbm.summarize([_record("plain", 10.0), _record("plain", 30.0), _record("plain", 20.0)])
        assert summary == {"plain": {"runs": 3, "inference_sec": 20.0, "rtf": 0.2}}

    def test_run_report_compares_its_own_two_modes(self):
        """Asking for words must not change the transcript."""
        report = _report(True, [_record("plain", 10.0), _record("words", 11.0, "a b c x")])
        assert report["plain_vs_words_drift"] == 0.25

    @staticmethod
    def _compared():
        off = _report(False, [_record("plain", 100.0)])
        on = _report(True, [_record("plain", 110.0, "a b c x"), {**_record("words", 121.0), "checks": {"words": 4}}])
        return wbm.compare(off, on)

    def test_compare(self):
        """Slowdown, word overhead and drift between the off run and the on run."""
        result = self._compared()
        assert (result["plain_slowdown_pct"], result["word_request_overhead_pct"]) == (10.0, 10.0)
        assert result["transcript_drift"] == 0.25
        assert result["word_checks"] == {"words": 4}

    def test_comparison_table(self):
        """The Markdown table carries every measure, word checks included."""
        table = wbm.comparison_markdown(self._compared())
        assert "| Plain slowdown from the setting (%) | 10.0 |" in table
        assert "| Word check words | 4 |" in table

    def test_compare_with_missing_sides(self):
        """A run with no measurements leaves blanks rather than failing."""
        result = wbm.compare(_report(False, []), _report(True, []))
        assert result["plain_slowdown_pct"] is None
        assert result["transcript_drift"] is None
        assert "| Plain slowdown from the setting (%) | n/a |" in wbm.comparison_markdown(result)

    def test_find_counterpart(self, tmp_path):
        """Only a report for the same audio with the setting the other way is a counterpart."""
        wbm.write_json(tmp_path / "intel-words-off-20261126T010000Z.json", _report(False, [], key="k1"))
        wbm.write_json(tmp_path / "intel-words-off-20261126T020000Z.json", _report(False, [], key="other"))
        wbm.write_json(tmp_path / "intel-words-on-20261126T030000Z.json", _report(True, [], key="k1"))
        found = wbm.find_counterpart(tmp_path, _report(True, [], key="k1"))
        assert found["meta"] == {"media": "movie.mkv", "audio_key": "k1", "words_enabled": False}
        assert wbm.find_counterpart(tmp_path, _report(True, [], key="missing")) is None
        assert json.loads((tmp_path / "intel-words-on-20261126T030000Z.json").read_text(encoding="utf-8"))["meta"]["words_enabled"]
