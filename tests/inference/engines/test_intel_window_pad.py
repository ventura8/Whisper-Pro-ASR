"""intel_window_pad: whole 30 s windows for OpenVINO GenAI, nothing from the padding returned."""

from types import SimpleNamespace
from unittest import mock

import numpy as np

from modules.inference.engines import intel_window_pad


def _chunk(start, end, text=" x"):
    return SimpleNamespace(start_ts=start, end_ts=end, text=text, token_ids=[1])


def _word(start, end, word=" x"):
    return SimpleNamespace(start_ts=start, end_ts=end, word=word, token_ids=[1])


def test_a_sliver_past_a_window_is_padded_to_the_next_window():
    """120 s + 171 samples, the length that crashed the word-timestamp pass, becomes 150 s."""
    audio = np.ones(120 * 16000 + 171, dtype=np.float32)
    window_audio, original = intel_window_pad.padded(audio)
    assert len(window_audio) == 150 * 16000
    assert original == (120 * 16000 + 171) / 16000
    real = len(audio)
    assert window_audio[:real].all()
    assert not window_audio[real:].any()


def test_whole_windows_are_left_alone():
    audio = np.ones(60 * 16000, dtype=np.float32)
    window_audio, _ = intel_window_pad.padded(audio)
    assert window_audio is audio


def test_anything_but_an_array_passes_through():
    assert intel_window_pad.padded("clip.wav") == ("clip.wav", 0.0)


def test_chunks_and_words_starting_in_the_padding_are_dropped_and_ends_held():
    """Whisper's "Thank you." in the zeros after the audio never comes back."""
    result = SimpleNamespace(
        chunks=[_chunk(0.0, 5.0, " Hello."), _chunk(118.0, 121.0, " there"), _chunk(120.5, 149.98, " Thank you.")],
        words=[_word(0.2, 0.6), _word(119.5, 120.4), _word(121.0, 121.5)],
        language="<|en|>",
    )
    out = intel_window_pad.trimmed(result, 120.01)
    assert [(c.start_ts, c.end_ts, c.text) for c in out.chunks] == [(0.0, 5.0, " Hello."), (118.0, 120.01, " there")]
    assert [(w.start_ts, w.end_ts) for w in out.words] == [(0.2, 0.6), (119.5, 120.01)]
    assert out.language == "<|en|>"


def test_a_result_without_words_keeps_none():
    out = intel_window_pad.trimmed(SimpleNamespace(chunks=[_chunk(0.0, 1.0)], words=None, language=None), 2.0)
    assert out.words is None
    assert len(out.chunks) == 1


def test_generate_decodes_padded_audio_and_returns_the_trimmed_result():
    pipeline = mock.MagicMock()
    pipeline.generate.return_value = SimpleNamespace(chunks=[_chunk(0.0, 1.0), _chunk(10.0, 30.0)], words=None, language="<|en|>")
    out = intel_window_pad.generate(pipeline, np.ones(5 * 16000, dtype=np.float32), SimpleNamespace(num_beams=1))
    assert len(pipeline.generate.call_args[0][0]) == 30 * 16000
    assert [c.start_ts for c in out.chunks] == [0.0]


def test_generate_on_whole_windows_returns_the_result_itself():
    pipeline = mock.MagicMock()
    result = SimpleNamespace(chunks=[], words=None, language=None)
    pipeline.generate.return_value = result
    assert intel_window_pad.generate(pipeline, np.ones(30 * 16000, dtype=np.float32), SimpleNamespace()) is result
