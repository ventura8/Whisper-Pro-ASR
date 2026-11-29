"""IntelWhisperEngine.transcribe with INTEL_SEGMENT_TIMING: what reaches the model, and the times out.

The mask must be exactly what it was (the decode may not change), and segment times move
only where the mask applied. intel_timing's own rules are pinned in test_intel_timing.py.
"""

import importlib
import sys
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest

SPEECH = [{"start": 1.0, "end": 2.0}]


@pytest.fixture(name="engine")
def fixture_engine(monkeypatch):
    """An engine on mocked OpenVINO whose pipeline returns one segment starting in silence (0.3 s)."""
    monkeypatch.setitem(sys.modules, "openvino_genai", mock.MagicMock())
    module = importlib.reload(importlib.import_module("modules.inference.engines.intel_engine"))
    engine = module.IntelWhisperEngine("/path/to/model", "CPU")
    chunk = SimpleNamespace(start_ts=0.3, end_ts=1.9, text=" Hello there")
    engine.pipeline.generate.return_value = SimpleNamespace(chunks=[chunk], language="en")
    return engine


def _transcribe(engine, setting=True, vad_filter=True, detect=None):
    detector = detect or mock.Mock(return_value=list(SPEECH))
    with (
        mock.patch("modules.core.config_intel_timing.INTEL_SEGMENT_TIMING", setting),
        mock.patch("modules.inference.pipeline.vad.get_speech_timestamps", detector),
    ):
        # The pad is pinned: _vad_tuning would otherwise take it from VAD_SPEECH_PAD_MS.
        audio = np.ones(16000 * 4, dtype=np.float32)
        segments, _ = engine.transcribe(audio, language="en", vad_filter=vad_filter, speech_pad_ms=500)
        return list(segments), detector


def test_a_start_in_the_silenced_audio_moves_to_the_speech_start_less_the_lead(engine):
    (segment,) = _transcribe(engine)[0]
    assert segment.start == pytest.approx(0.7)
    assert segment.end == pytest.approx(1.9)
    assert segment.text == " Hello there"


def test_the_model_hears_the_same_padded_mask_either_way(engine):
    """VAD runs unpadded and the pad is applied by the engine: the mask is today's 0.5-2.5 s."""
    _, detector = _transcribe(engine)
    assert detector.call_args.kwargs["speech_pad_ms"] == 0
    audio = engine.pipeline.generate.call_args[0][0]
    pad_start, pad_end = 8000, 40000
    assert np.all(audio[:pad_start] == 0.0)
    assert np.all(audio[pad_start:pad_end] == 1.0)
    assert np.all(audio[pad_end:] == 0.0)


def test_with_the_setting_off_the_decoders_times_are_returned_untouched(engine):
    padded = [{"start": 0.5, "end": 2.5}]
    (segment,) = _transcribe(engine, setting=False, detect=mock.Mock(return_value=padded))[0]
    assert segment.start == pytest.approx(0.3)


def test_without_vad_nothing_was_silenced_so_nothing_moves(engine):
    (segment,) = _transcribe(engine, vad_filter=False)[0]
    assert segment.start == pytest.approx(0.3)


def test_a_failed_vad_leaves_the_times_alone(engine):
    (segment,) = _transcribe(engine, detect=mock.Mock(side_effect=RuntimeError("vad down")))[0]
    assert segment.start == pytest.approx(0.3)


def test_a_gap_fill_slice_is_corrected_on_its_own_timeline(engine):
    """gap_filling transcribes a slice file and offsets the result: the correction is slice-local."""
    with mock.patch("modules.inference.pipeline.vad.decode_audio", return_value=np.ones(16000 * 4, dtype=np.float32)):
        (segment,) = _transcribe_path(engine, "/tmp/gap-slice.wav")
    assert segment.start == pytest.approx(0.7)


def _transcribe_path(engine, path):
    with (
        mock.patch("modules.core.config_intel_timing.INTEL_SEGMENT_TIMING", True),
        mock.patch("modules.inference.pipeline.vad.get_speech_timestamps", mock.Mock(return_value=list(SPEECH))),
    ):
        segments, _ = engine.transcribe(path, language="en", vad_filter=True, speech_pad_ms=500)
        return list(segments)
