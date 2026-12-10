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


def test_generate_srt_keeps_word_only_segment_for_highlighting() -> None:
    """A segment with words but blank text is still a cue when words are highlighted."""
    segment = {"start": 0.0, "end": 1.0, "text": "", "words": [{"start": 0.0, "end": 1.0, "word": "Hi"}]}
    with mock.patch("modules.core.config.SUBTITLE_PROMO_ENABLED", False):
        srt = utils.generate_srt({"segments": [segment]}, highlight_words=True)
    assert "Hi" in srt
    assert "[No dialogue detected]" not in srt
