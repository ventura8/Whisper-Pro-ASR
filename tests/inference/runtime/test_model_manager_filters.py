"""Tests for model_manager post-processing filters."""

from unittest import mock

from modules.inference.runtime import model_manager


def test_post_process_silence_threshold():
    """Test that low probability segments are dropped."""
    # Mock config
    with mock.patch("modules.core.config.HALLUCINATION_SILENCE_THRESHOLD", 0.85):
        with mock.patch("modules.core.config.HALLUCINATION_PHRASES", []):
            segments = [
                {"text": "Normal speech", "probability": 0.90},
                {"text": "Ghost noise", "probability": 0.80},
                {"text": "Clear speech", "probability": 0.99},
            ]
            result = {"segments": segments}

            processed = model_manager._post_process_results(result, "dummy")

            assert [segment["text"] for segment in processed["segments"]] == ["Normal speech", "Clear speech"]


def test_post_process_repetition_threshold():
    """Test that repetitive segments are dropped after threshold."""
    with mock.patch("modules.core.config.HALLUCINATION_REPETITION_THRESHOLD", 2):
        with mock.patch("modules.core.config.HALLUCINATION_PHRASES", []):
            segments = [
                {"text": "Loop", "probability": 0.9},
                {"text": "Loop", "probability": 0.9},  # 1 repetition (allowed)
                {"text": "Loop", "probability": 0.9},  # 2 repetitions (dropped)
                {"text": "Break", "probability": 0.9},
                {"text": "Loop", "probability": 0.9},  # Reset
            ]
            result = {"segments": segments}

            # _post_process_results logs info, so we can let it run
            processed = model_manager._post_process_results(result, "dummy")

            p_segments = processed["segments"]
            assert [segment["text"] for segment in p_segments] == ["Loop", "Loop", "Break", "Loop"]


def test_post_process_phrases():
    """Test that known hallucination phrases are dropped."""
    with mock.patch("modules.core.config.HALLUCINATION_PHRASES", ["bad phrase"]):
        segments = [
            {"text": "Good text", "probability": 0.9},
            {"text": "Bad phrase", "probability": 0.9},
            # Keep if too long diff, logic: len(clean) < len(phrase) + 10
            {"text": "Bad phrase here", "probability": 0.9},
        ]
        result = {"segments": segments}

        processed = model_manager._post_process_results(result, "dummy")

        # Both phrase hits are dropped whole: "Bad phrase here" contains the phrase.
        assert [segment["text"] for segment in processed["segments"]] == ["Good text"]


def test_post_process_drops_segments_left_without_text():
    """A filtered or empty segment leaves the result, words and all, instead of becoming an empty cue."""
    with mock.patch("modules.core.config.HALLUCINATION_PHRASES", ["bad phrase"]):
        segments = [
            {"start": 0.0, "end": 1.0, "text": "Kept", "probability": 0.9, "words": [{"word": "Kept"}]},
            {"start": 1.0, "end": 2.0, "text": "Bad phrase", "probability": 0.9, "words": [{"word": "Bad"}]},
            {"start": 2.0, "end": 3.0, "text": "   ", "probability": 0.9},
            {"start": 3.0, "end": 4.0, "text": "Also kept", "probability": 0.9},
        ]
        processed = model_manager._post_process_results({"segments": segments}, "dummy")

    assert [(seg["start"], seg["text"]) for seg in processed["segments"]] == [(0.0, "Kept"), (3.0, "Also kept")]
    assert processed["segments"][0]["words"] == [{"word": "Kept"}]


def test_post_process_dropping_every_segment_leaves_an_empty_list():
    """When every segment is filtered the list is empty, so the writers fall back to their placeholder."""
    with mock.patch("modules.core.config.HALLUCINATION_PHRASES", ["you"]):
        processed = model_manager._post_process_results({"segments": [{"text": "you", "probability": 0.9}]}, "dummy")

    assert processed["segments"] == []


def test_post_process_drops_punctuation_only_segments():
    """A "." or "..." segment is as empty as a blank one; a music note is not."""
    with (
        mock.patch("modules.core.config.HALLUCINATION_PHRASES", []),
        mock.patch("modules.core.config.HALLUCINATION_SILENCE_THRESHOLD", 0.5),
    ):
        segments = [
            {"start": 0.0, "end": 1.0, "text": "Real.", "probability": 0.9},
            {"start": 1.0, "end": 30.0, "text": ".", "probability": 0.9},
            {"start": 30.0, "end": 31.0, "text": " ... ", "probability": 0.9},
            {"start": 31.0, "end": 32.0, "text": "♪", "probability": 0.9},
            {"start": 32.0, "end": 33.0, "text": "42", "probability": 0.9},
        ]
        processed = model_manager._post_process_results({"segments": segments}, "dummy")

    assert [seg["text"] for seg in processed["segments"]] == ["Real.", "♪", "42"]
