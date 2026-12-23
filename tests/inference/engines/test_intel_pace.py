"""A slow device gets shorter decodes, so that none of them is taken for a stuck one."""

from types import SimpleNamespace

import numpy as np
import pytest

from modules.inference.engines import intel_engine, intel_pace
from modules.inference.runtime import model_segment_processing

RATE = intel_pace.SAMPLE_RATE
A310 = 22 * 60 / 300  # 22 minutes for 5 minutes of audio
INFO = SimpleNamespace(language="en", language_probability=1.0, duration=600.0)


def _loud(seconds):
    return np.ones(round(seconds * RATE), dtype=np.float32)


@pytest.mark.parametrize("pace", [0.0, 0.05, 1.9])
def test_a_device_that_is_fast_enough_keeps_whole_chunks(pace):
    assert intel_pace.parts(_loud(300), pace) == [(0, 300 * RATE)]


@pytest.mark.parametrize("pace", [A310, 20.0, 1000.0])
def test_the_parts_cover_the_audio_without_a_gap(pace):
    audio = _loud(300)
    parts = intel_pace.parts(audio, pace)
    assert len(parts) > 1
    assert [parts[0][0], parts[-1][1]] == [0, len(audio)]
    assert [stop for _, stop in parts[:-1]] == [first for first, _ in parts[1:]]


def test_each_part_stays_far_below_the_limit():
    slowest = max(stop - first for first, stop in intel_pace.parts(_loud(300), A310)) / RATE * A310
    assert slowest < 1800 / 2


def test_a_cut_is_made_where_it_is_quiet():
    audio = _loud(300)
    target = round(intel_pace.LONGEST_DECODE_SEC / A310 * RATE)
    first, stop = target + 2 * RATE, target + 3 * RATE
    audio[first:stop] = 0.0
    cut = intel_pace.parts(audio, A310)[0][1]
    assert first < cut < stop


def test_no_limit_means_no_cut(monkeypatch):
    """ASR_WORKER_CALL_TIMEOUT_SEC=0 turns the deadline off."""
    monkeypatch.setattr(intel_pace, "LONGEST_DECODE_SEC", 0.0)
    assert len(intel_pace.parts(_loud(300), A310)) == 1


@pytest.fixture(name="slow_engine")
def _slow_engine(monkeypatch):
    """``(transcribe, decoded)``: an engine at the A310's pace, two lines for each decode."""
    clock, decoded = [0.0], []

    def generate(_pipeline, audio, _config):
        seconds = len(audio) / RATE
        decoded.append(seconds)
        clock[0] += seconds * A310
        lines = [SimpleNamespace(start_ts=at, end_ts=at + 1.0, text="line") for at in (0.0, 2.0)]
        return SimpleNamespace(chunks=lines, words=None, language="en")

    monkeypatch.setattr(intel_engine.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(intel_engine.intel_window_pad, "generate", generate)
    engine = intel_engine.IntelWhisperEngine.__new__(intel_engine.IntelWhisperEngine)
    engine.pipeline = None
    options = {"gen_config": SimpleNamespace(num_beams=1), "info": INFO, "lock_language": False}
    return lambda chunk: engine._transcribe_chunk(_loud(300), chunk, **options), decoded


def test_the_engine_shortens_its_decodes_after_a_slow_one(slow_engine):
    """The first chunk measures; the next one is cut, and its lines stay on the film's timeline."""
    transcribe, decoded = slow_engine
    first = list(transcribe((1, 2, 0.0, 300.0)))
    second = list(transcribe((2, 2, 300.0, 600.0)))

    assert decoded[0] == 300.0
    assert len(decoded) > 2
    assert sum(decoded[1:]) == pytest.approx(300.0)
    assert [line.start for line in first] == [0.0, 2.0]
    starts = [300.0 + sum(decoded[1:n]) for n in range(1, len(decoded))]
    assert [line.start for line in second] == pytest.approx([at for start in starts for at in (start, start + 2.0)])


def test_a_pause_keeps_the_whole_part_and_starts_no_other(slow_engine):
    transcribe, decoded = slow_engine
    list(transcribe((1, 2, 0.0, 300.0)))
    kept, paused = model_segment_processing.consume_until_pause(
        transcribe((2, 2, 300.0, 600.0)), INFO, "transcribe", diarize=False, pause_pending=lambda: True
    )
    assert paused
    assert len(decoded) == 2
    assert [line["start"] for line in kept] == [300.0, 302.0]


def test_every_part_says_when_its_last_line_is_out(slow_engine):
    transcribe, decoded = slow_engine
    list(transcribe((1, 2, 0.0, 300.0)))
    ready = [line.more_ready for line in transcribe((2, 2, 300.0, 600.0))]
    assert ready == [True, False] * (len(decoded) - 1)
