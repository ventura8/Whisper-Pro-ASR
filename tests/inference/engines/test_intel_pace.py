"""A slow device gets shorter decodes, so that none of them is taken for a stuck one."""

from types import SimpleNamespace

import numpy as np
import pytest

from modules.inference.engines import intel_engine, intel_pace

RATE = intel_pace.SAMPLE_RATE
A310 = 22 * 60 / 300  # 22 minutes for 5 minutes of audio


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


def test_the_engine_shortens_its_decodes_after_a_slow_one(monkeypatch):
    """The first chunk measures; the next one is cut, and its lines stay on the film's timeline."""
    clock, decoded = [0.0], []

    def generate(_pipeline, audio, _config):
        seconds = len(audio) / RATE
        decoded.append(seconds)
        clock[0] += seconds * A310
        return SimpleNamespace(chunks=[SimpleNamespace(start_ts=0.0, end_ts=1.0, text="line")], words=None, language="en")

    monkeypatch.setattr(intel_engine.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(intel_engine.intel_window_pad, "generate", generate)
    engine = intel_engine.IntelWhisperEngine.__new__(intel_engine.IntelWhisperEngine)
    engine.pipeline = None
    options = {"gen_config": SimpleNamespace(num_beams=1), "info": SimpleNamespace(language="en"), "lock_language": False}

    first = list(engine._transcribe_chunk(_loud(300), (1, 2, 0.0, 300.0), **options))
    second = list(engine._transcribe_chunk(_loud(300), (2, 2, 300.0, 600.0), **options))

    assert decoded[0] == 300.0 and len(decoded) == 1 + len(second) > 2
    assert sum(decoded[1:]) == pytest.approx(300.0)
    assert [line.start for line in first] == [0.0]
    assert [line.start for line in second] == pytest.approx([300.0 + sum(decoded[1:n]) for n in range(1, len(decoded))])
