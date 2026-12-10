"""Focused tests for subtitle generation fallbacks."""

from unittest import mock

from modules.core import utils


def _build_srt_result(text: str, start: float = 0.0, end: float = 1.0) -> dict[str, object]:
    return {"text": text, "segments": [{"start": start, "end": end, "text": text}]}


def test_generate_srt_standard_case() -> None:
    """Test SRT generation for a standard segment payload."""
    srt = utils.generate_srt(_build_srt_result("Hello world"))
    assert "00:00:00,000 --> 00:00:01,000" in srt
    assert "Hello world" in srt


def test_generate_srt_without_segments_uses_text_fallback() -> None:
    """Test SRT generation when only top-level text is provided."""
    srt = utils.generate_srt({"text": "Simple text"})
    assert "Simple text" in srt
    assert "00:00:00,000 --> 00:00:05,000" in srt


def test_generate_srt_empty_result_uses_placeholder() -> None:
    """Test SRT generation for an empty result payload."""
    srt = utils.generate_srt({})
    assert "[No dialogue detected]" in srt


def test_generate_srt_skips_segments_without_text() -> None:
    """A segment with times but no text never becomes an empty cue, and numbering stays continuous."""
    result = {
        "segments": [
            {"start": 0.0, "end": 1.0, "text": "First"},
            {"start": 1.0, "end": 2.0, "text": ""},
            {"start": 2.0, "end": 3.0, "text": "  "},
            {"start": 3.0, "end": 4.0, "text": "Second"},
        ]
    }
    with mock.patch("modules.core.config.SUBTITLE_PROMO_ENABLED", False):
        srt = utils.generate_srt(result)
    assert srt.split("\n\n", maxsplit=1)[0] == "1\n00:00:00,000 --> 00:00:01,000\nFirst"
    assert "2\n00:00:03,000 --> 00:00:04,000\nSecond" in srt
    assert "00:00:01,000 -->" not in srt
    assert "00:00:02,000 -->" not in srt


def test_generate_vtt_skips_segments_without_text() -> None:
    """VTT drops empty segments the same way."""
    result = {"segments": [{"start": 0.0, "end": 1.0, "text": ""}, {"start": 1.0, "end": 2.0, "text": "Only"}]}
    with mock.patch("modules.core.config.SUBTITLE_PROMO_ENABLED", False):
        vtt = utils.generate_vtt(result)
    assert "00:00:00.000 -->" not in vtt
    assert "1\n00:00:01.000 --> 00:00:02.000\nOnly" in vtt


def test_generate_srt_all_segments_empty_uses_placeholder() -> None:
    """Segments that are all empty fall back to the no-dialogue placeholder, not to empty cues."""
    with mock.patch("modules.core.config.SUBTITLE_PROMO_ENABLED", False):
        srt = utils.generate_srt({"text": "", "segments": [{"start": 4.0, "end": 5.0, "text": " "}]})
    assert srt == "1\n00:00:00,000 --> 00:00:05,000\n[No dialogue detected]\n"


def test_generate_srt_word_only_segment_is_not_a_cue() -> None:
    """A segment's own text decides, as in post-processing: words alone do not make a cue."""
    segment = {"start": 0.0, "end": 1.0, "text": "", "words": [{"start": 0.0, "end": 1.0, "word": "Hi"}]}
    with mock.patch("modules.core.config.SUBTITLE_PROMO_ENABLED", False):
        for highlight in (False, True):
            assert utils.generate_srt({"segments": [segment]}, highlight_words=highlight) == _PLACEHOLDER_SRT


_PLACEHOLDER_SRT = "1\n00:00:00,000 --> 00:00:05,000\n[No dialogue detected]\n"
_RENDERED = "1\n00:00:00,000 --> 00:00:03,000\nMade with Whisper Pro ASR\n"


def test_generate_srt_all_filtered_ignores_rendered_top_level_text() -> None:
    """The pipeline stores rendered SRT in "text"; an all-empty result must not wrap it in a cue."""
    with mock.patch("modules.core.config.SUBTITLE_PROMO_ENABLED", False):
        assert utils.generate_srt({"text": _RENDERED, "segments": []}) == _PLACEHOLDER_SRT
        assert utils.generate_srt({"text": _RENDERED, "segments": [{"start": 1.0, "end": 2.0, "text": ""}]}) == _PLACEHOLDER_SRT


def test_generate_txt_uses_segments_whenever_present() -> None:
    """TXT joins the segments' text, skipping empty ones, and never falls back to rendered text."""
    assert utils.generate_txt({"text": _RENDERED, "segments": []}) == ""
    segments = [{"text": "Hi"}, {"text": " "}, {"text": "there", "speaker": "S1"}]
    assert utils.generate_txt({"text": _RENDERED, "segments": segments}) == "Hi\n[S1]: there"
    assert utils.generate_txt({"text": " plain "}) == "plain"


def test_generate_srt_skips_punctuation_only_segments() -> None:
    """A "..." segment never becomes a cue."""
    result = {"segments": [{"start": 0.0, "end": 1.0, "text": "..."}, {"start": 1.0, "end": 2.0, "text": "Hi."}]}
    with mock.patch("modules.core.config.SUBTITLE_PROMO_ENABLED", False):
        assert utils.generate_srt(result) == "1\n00:00:01,000 --> 00:00:02,000\nHi.\n"


def test_punctuation_only_top_level_text_is_no_dialogue() -> None:
    """Without a segments list, top-level text of only punctuation is treated as no dialogue."""
    with mock.patch("modules.core.config.SUBTITLE_PROMO_ENABLED", False):
        assert utils.generate_srt({"text": "..."}) == "1\n00:00:00,000 --> 00:00:05,000\n[No dialogue detected]\n"
    assert utils.generate_txt({"text": " . "}) == ""
    assert utils.generate_txt({"text": "Hi."}) == "Hi."
