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


def _quiet_at(audio, second):
    first, stop = round((second - 0.3) * RATE), round((second + 0.3) * RATE)
    audio[first:stop] = 0.0
    return audio


def test_an_edge_inside_speech_moves_to_a_quiet_moment():
    audio = _quiet_at(_loud(900), 303.0)
    speech = [{"start": 0.0, "end": 590.0}, {"start": 610.0, "end": 900.0}]
    points = intel_pace.quiet_points(audio, [0.0, 300.0, 600.0, 900.0], speech)
    assert points == [0.0, pytest.approx(303.0, abs=0.3), 600.0, 900.0]


def test_an_edge_moves_when_the_speech_is_not_known():
    assert intel_pace.quiet_points(_quiet_at(_loud(600), 297.0), [0.0, 300.0, 600.0], []) == [0.0, pytest.approx(297.0, abs=0.3), 600.0]


def test_the_edges_of_a_clip_stay():
    """Another language may follow a clip."""
    audio = _quiet_at(_quiet_at(_loud(900), 303.0), 398.0)
    spans = intel_pace.quiet_spans(audio, [(0.0, 300.0), (300.0, 400.0), (400.0, 700.0), (700.0, 701.0)], [0.0, 400.0, 400.0, 701.0])
    assert spans[0] == (0.0, pytest.approx(303.0, abs=0.3))
    assert spans[1] == (spans[0][1], 400.0)
    assert spans[2][0] == 400.0
    assert 695.0 <= spans[2][1] == spans[3][0] < 701.0


def test_an_edge_that_was_rounded_is_still_the_clip_s_own():
    clips = [0.0, 100.00001, 100.00001, 200.0]
    spans = [(0.0, 100.0), (100.0, 200.0)]
    assert intel_pace.quiet_spans(_quiet_at(_loud(200), 103.0), spans, clips) == spans


def test_very_short_chunks_keep_their_order():
    points = [float(at) for at in range(0, 101, 5)]
    assert intel_pace.quiet_points(_quiet_at(_loud(100), 52.0), points, []) == points


def test_the_engine_decodes_up_to_the_quiet_moment(slow_engine, monkeypatch):
    _transcribe, decoded = slow_engine
    monkeypatch.setattr(intel_pace, "LONGEST_DECODE_SEC", 0.0)
    engine = intel_engine.IntelWhisperEngine.__new__(intel_engine.IntelWhisperEngine)
    engine.pipeline = object()
    monkeypatch.setattr(engine, "_get_speech_ts_safe", lambda *_args, **_kwargs: (None, [{"start": 0.0, "end": 600.0}]))
    monkeypatch.setattr(engine, "prepare_gen_config", lambda *_args, **_kwargs: SimpleNamespace(num_beams=1))
    segments, _info = engine.transcribe(_quiet_at(_loud(600), 304.0), language="en")
    assert len(list(segments)) == 4
    assert decoded == pytest.approx([304.0, 296.0], abs=0.3)


WORDS = [(at * 0.5, at * 0.5 + 0.5) for at in range(1200)]  # 600 s of speech without any pause


def _hear(audio, _config, size=8):
    """A decoder that knows the words whole; one that is cut comes out as "?"."""
    begin, stop = audio[0], audio[-1] + 1 / RATE
    heard = [(number, start, end) for number, (start, end) in enumerate(WORDS) if end > begin + 1e-3 and start < stop - 1e-3]
    lines = [heard[at:][:size] for at in range(0, len(heard), size)]
    chunks = []
    for line in lines:
        text = " ".join(str(n) if start > begin - 1e-3 and end < stop + 1e-3 else "?" for n, start, end in line)
        chunks.append(SimpleNamespace(start_ts=max(line[0][1] - begin, 0.0), end_ts=min(line[-1][2], stop) - begin, text=text))
    return SimpleNamespace(chunks=chunks, words=None, language="en")


@pytest.mark.parametrize("pace", [0.0, A310])
@pytest.mark.parametrize("clips", [None, [0.0, 600.0]])
def test_every_word_is_heard_whole_in_speech_without_a_pause(monkeypatch, pace, clips):
    """The audio is its own clock, so the decoder knows which words a cut went through."""
    audio = np.arange(600 * RATE, dtype=np.float64) / RATE
    monkeypatch.setattr(intel_engine.intel_window_pad, "generate", lambda _pipeline, part, config: _hear(part, config))
    monkeypatch.setattr(intel_engine.intel_pace, "measured", lambda *_args: pace)
    monkeypatch.setattr(intel_engine.IntelWhisperEngine, "_prepare_transcription_audio", lambda _self, samples: samples)
    engine = intel_engine.IntelWhisperEngine.__new__(intel_engine.IntelWhisperEngine)
    engine.pipeline = object()
    monkeypatch.setattr(engine, "_get_speech_ts_safe", lambda *_args, **_kwargs: (None, [{"start": 0.0, "end": 600.0}]))
    monkeypatch.setattr(engine, "prepare_gen_config", lambda *_args, **_kwargs: SimpleNamespace(num_beams=1))
    segments, _info = engine.transcribe(audio, language="en", **({"clip_timestamps": clips} if clips else {}))
    assert " ".join(line.text for line in segments).split() == [str(n) for n in range(1200)]


def test_a_line_is_kept_when_holding_it_back_would_not_move_on():
    lines = [SimpleNamespace(start=300.0, end=305.0), SimpleNamespace(start=305.0, end=360.0)]
    assert intel_pace.hold_back(lines, 300.0, True) == (lines, None)
    assert intel_pace.hold_back(lines, 290.0, True) == (lines[:1], 305.0)
    assert intel_pace.hold_back(lines, 290.0, False) == (lines, None)
