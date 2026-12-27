"""A job survives a killed, hung or broken worker, end to end over a real worker process.

From the crash reports of v1.6.5: a FASTER-WHISPER worker killed by signal 9 in a 47-minute
file, five INTEL-WHISPER jobs in a row lost to one ``CL_OUT_OF_RESOURCES``, and a language
detection that waited out the 30-minute deadline. The invariants: every line comes back once
and in order, a retry runs in a new process, retries are bounded, and a request the engine
rejects is not repeated.
"""

import json
import wave

import pytest

from modules.inference.engines import isolated_engine, worker_channel
from modules.inference.pipeline.preprocessing import isolated as isolated_prep
from modules.inference.runtime import resumable_decode
from tests.inference.recovery import worker

_LIVE_TEXT = resumable_decode.model_segment_processing._update_live_srt_metadata
ALL_LINES = [f"second {second}" for second in range(worker.FILE_SEC)]
_UNITS = {
    "INTEL-WHISPER": {"id": "GPU.0", "type": "GPU", "name": "Intel GPU"},
    "FASTER-WHISPER": {"id": "CPU", "type": "CPU", "name": "Host CPU"},
}


@pytest.fixture(name="audio")
def _audio(tmp_path):
    path = tmp_path / "film.wav"
    with wave.open(str(path), "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", ""))
        wav.writeframes(b"\x10\x00" * 16000 * worker.FILE_SEC)
    return str(path)


@pytest.fixture(name="start")
def _start(tmp_path, monkeypatch):
    """Build an engine whose attempts fail as listed; ``.attempts()`` tells how they ran."""
    channels = []
    monkeypatch.setattr(resumable_decode.model_segment_processing, "_update_live_srt_metadata", lambda *a, **k: None)
    monkeypatch.setattr(resumable_decode.model_segment_processing, "_update_segment_progress", lambda *a, **k: None)
    monkeypatch.setattr(resumable_decode.model_segment_processing, "_maybe_log_segment_progress", lambda *a, **k: None)

    def build(engine_type, *failures, deadline=60.0):
        script = tmp_path / "plan.json"
        script.write_text(json.dumps([{"fail": failure} for failure in failures]))
        monkeypatch.setenv(worker.PLAN_ENV, str(script))
        channel = worker_channel.WorkerChannel(
            worker.worker_main,
            name="recovery-worker",
            log_tag=engine_type,
            call_timeout_sec=60.0,
            command_timeouts={"transcribe": deadline, "detect_language_regions": deadline},
        )
        channels.append(channel)
        monkeypatch.setitem(isolated_engine._CHANNELS, engine_type, channel)
        engine = isolated_engine.IsolatedEngine(engine_type, "model", _UNITS[engine_type])
        return engine, lambda: worker.plan(script)

    yield build
    for channel in channels:
        channel.shutdown()


def _decode(engine, audio):
    clips = None
    call = {"language": "ro", "task": "transcribe", "vad_filter": False}
    if engine.engine_type == "FASTER-WHISPER":
        clips = [{"start": 0.0, "end": float(worker.FILE_SEC)}]
        call["clip_timestamps"] = [0.0, float(worker.FILE_SEC)]
    consume = {"task": "transcribe", "diarize": False, "preemption_check": lambda: None}
    return resumable_decode.decode(engine, audio, call, clips, consume=consume)


@pytest.mark.parametrize("engine_type", ["INTEL-WHISPER", "FASTER-WHISPER"])
@pytest.mark.parametrize("failure", ["kill", "fault", "kill at once", "fault at once"])
def test_a_failed_worker_costs_no_line_and_repeats_none(start, audio, engine_type, failure):
    """The rest is decoded in a new process, from where the first one stopped."""
    engine, attempts = start(engine_type, failure)
    segments, info = _decode(engine, audio)
    assert [segment["text"] for segment in segments] == ALL_LINES
    assert [segment["start"] for segment in segments] == [float(second) for second in range(worker.FILE_SEC)]
    assert info.language == "ro"
    first, second = attempts()
    assert first["pid"] != second["pid"]


def test_a_hung_decode_is_replaced(start, audio):
    """The deadline ends the hang; the lines before it are kept."""
    engine, attempts = start("INTEL-WHISPER", "hang", deadline=8.0)
    assert [segment["text"] for segment in _decode(engine, audio)[0]] == ALL_LINES
    assert len(attempts()) == 2


def test_an_intel_gpu_that_fails_twice_hands_the_rest_to_the_cpu(start, audio):
    """And says so: the dashboard reads ``device``."""
    engine, attempts = start("INTEL-WHISPER", "fault", "fault")
    assert [segment["text"] for segment in _decode(engine, audio)[0]] == ALL_LINES
    assert [attempt["device"] for attempt in attempts()] == ["GPU.0", "GPU.0", "CPU"]
    assert engine.device == "CPU"
    engine.unload()
    engine.restart()
    _decode(engine, audio)
    assert engine.device == "GPU.0", "the accelerator is tried again after an unload"


@pytest.mark.parametrize(
    ("engine_type", "failures", "count"),
    [("INTEL-WHISPER", ["fault at once"] * 5, 3), ("FASTER-WHISPER", ["kill"] * 5, 2), ("INTEL-WHISPER", ["bad request"] * 5, 1)],
)
def test_attempts_are_bounded_and_a_rejected_request_is_not_repeated(start, audio, engine_type, failures, count):
    """A failure that keeps coming back is reported, not retried for ever."""
    engine, attempts = start(engine_type, *failures)
    with pytest.raises(worker_channel.WorkerError):
        _decode(engine, audio)
    assert sum("pid" in attempt for attempt in attempts()) == count


@pytest.mark.parametrize("failure", ["kill", "fault", "hang"])
def test_detection_delivers_every_region_once(start, audio, failure):
    """The third region's worker fails; the two results in hand are not sent again."""
    engine, _attempts = start("INTEL-WHISPER", "", "", failure, deadline=8.0)
    regions = [{"start": float(second), "end": float(second + 1)} for second in range(4)]
    events = list(engine.detect_language_regions(audio, regions))
    assert [event["index"] for event in events] == [0, 1, 2, 3]
    assert {event["result"]["language"] for event in events} == {"ro"}


def test_single_detection_recovers_and_gives_up(start, audio):
    """A broken GPU context is an error, never "en" at 0%."""
    engine, _attempts = start("INTEL-WHISPER", "fault")
    assert engine.detect_language(audio)[0] == "ro"
    engine, _attempts = start("INTEL-WHISPER", "fault", "fault", "fault")
    with pytest.raises(worker_channel.WorkerReportedError, match="CL_OUT_OF_RESOURCES"):
        engine.detect_language(audio)


def test_a_killed_worker_frees_the_idle_separation_model_first(start, audio, monkeypatch):
    """Memory is what the kernel kills for."""
    released = []
    monkeypatch.setattr(isolated_prep, "release_idle", lambda: released.append(True))
    engine, _attempts = start("FASTER-WHISPER", "kill")
    _decode(engine, audio)
    assert released == [True]


def test_a_replacement_that_breaks_while_loading_is_replaced_too(start, audio):
    """The CPU try once ran in the very process that had reported the broken GPU context."""
    engine, attempts = start("INTEL-WHISPER", "kill", worker.LOAD_FAULT)
    assert [segment["text"] for segment in _decode(engine, audio)[0]] == ALL_LINES
    assert [attempt["device"] for attempt in attempts()] == ["GPU.0", "GPU.0", "CPU"]
    assert len({attempt["pid"] for attempt in attempts()}) == 3


def test_the_live_text_continues_after_a_failure(start, audio, monkeypatch):
    """The dashboard lost the lines before the failure and numbered the rest from 1."""
    engine, _attempts = start("INTEL-WHISPER", "kill")
    processing, shown = resumable_decode.model_segment_processing, []
    monkeypatch.setattr(processing, "_update_live_srt_metadata", _LIVE_TEXT)
    monkeypatch.setattr(processing.scheduler, "update_task_metadata", lambda **data: shown.append(data["live_text"]))
    _decode(engine, audio)
    blocks = shown[-1].strip().split("\n\n")
    assert [block.splitlines()[0] for block in blocks] == [str(number) for number in range(1, worker.FILE_SEC + 1)]
    assert [block.splitlines()[-1] for block in blocks] == ALL_LINES


@pytest.mark.parametrize("full, devices", [(1, ["cuda:0", "cuda:0"]), (2, ["cuda:0", "cuda:0", "CPU"])])
def test_a_full_graphics_card_does_not_fail_the_request(start, audio, monkeypatch, full, devices):
    """From a crash report: another program held the card, the model did not load, and the client got a 500."""
    released = []
    monkeypatch.setattr(isolated_prep, "release_idle", lambda: released.append(True))
    monkeypatch.setitem(_UNITS, "FASTER-WHISPER", {"id": "cuda:0", "type": "CUDA", "name": "NVIDIA GPU 0"})
    engine, attempts = start("FASTER-WHISPER", *[worker.LOAD_FULL] * full)
    assert [segment["text"] for segment in _decode(engine, audio)[0]] == ALL_LINES
    assert [attempt["device"] for attempt in attempts()] == devices
    assert released == [True], "the separation model shares the card"


def test_a_model_that_cannot_load_anywhere_is_still_an_error(start):
    """Bounded: the card twice and the CPU once."""
    with pytest.raises(worker_channel.WorkerReportedError, match="out of memory"):
        start("INTEL-WHISPER", *[worker.LOAD_FULL] * 5)
