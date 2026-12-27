"""A real inference worker whose engine fails on cue, for the recovery tests.

Everything but the model is real: the process, the pipe and the streaming handlers. The test
image has no faster-whisper, whose decoder reads the audio, so a WAV reader stands in for it. The
failures are scripted in a file, because a replaced worker is a new process
and must know which attempt it is.
"""

import json
import os
import signal
import time
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from modules.inference.engines import inference_worker
from modules.inference.pipeline import vad

PLAN_ENV = "RECOVERY_TEST_PLAN"
LOAD_FAULT = "fault on load"
LOAD_FULL = "full on load"
#: Seconds of audio in the file the tests decode; one segment and one region per second.
FILE_SEC = 6
FAULT = "Exception from src/inference/src/cpp/infer_request.cpp:224: [GPU] clFlush, error code: -5 CL_OUT_OF_RESOURCES"


def plan(path: Path) -> list[dict]:
    """The attempts so far, each with the device it ran on, then those still scripted."""
    return json.loads(path.read_text())


def _next_failure(device: str) -> str:
    path = Path(os.environ[PLAN_ENV])
    state = plan(path)
    step = next((item for item in state if "device" not in item), None)
    if step is None:
        step = {"fail": ""}
        state.append(step)
    step.update(device=device, pid=os.getpid())
    path.write_text(json.dumps(state))
    return step["fail"]


def _fail(kind: str) -> None:
    if kind == "kill":
        os.kill(os.getpid(), signal.SIGKILL)
    if kind == "hang":
        time.sleep(60)
    if kind == "fault":
        raise RuntimeError(FAULT)
    if kind == "bad request":
        raise ValueError("unsupported language")


class ScriptedEngine:
    """Says which second of the file it hears, and fails where the plan says."""

    def __init__(self, unit: dict) -> None:
        self.device = unit.get("asr_device", unit["id"])

    def transcribe(self, audio_path, clip_timestamps=None, **_params):
        """One line per second of what it was given, failing after the second line."""
        length = round(len(_read_wav(audio_path)) / 16000)
        failure = _next_failure(self.device)
        first = round(clip_timestamps[0]) if clip_timestamps else 0
        if failure.endswith("at once"):
            _fail(failure.removesuffix(" at once"))
        info = SimpleNamespace(language="ro", language_probability=1.0, duration=float(length))
        return self._lines(first, length, failure), info

    def _lines(self, first: int, length: int, failure: str):
        # A slice holds the end of the file, so its length says where it starts.
        origin = FILE_SEC - length
        for index, second in enumerate(range(first, length)):
            if index == 2:
                _fail(failure)
            yield SimpleNamespace(start=float(second), end=float(second + 1), text=f"second {origin + second}", words=None)

    def detect_language(self, _audio):
        """Fails on the first window of an attempt the plan fails."""
        _fail(_next_failure(self.device))
        return "ro", 0.9, [("ro", 0.9)]


def _read_wav(path: str):
    with wave.open(path) as wav:
        return np.frombuffer(wav.readframes(wav.getnframes()), dtype=np.int16).astype(np.float32) / 32768


def _fail_on_load(unit: dict) -> None:
    """Fail this load when it is the next scripted failure."""
    waiting = [step["fail"] for step in plan(Path(os.environ[PLAN_ENV])) if "device" not in step]
    message = {LOAD_FAULT: FAULT, LOAD_FULL: "CUDA failed with error out of memory"}.get(waiting[0]) if waiting else None
    if message:
        _next_failure(unit.get("asr_device", unit["id"]))
        raise RuntimeError(message)


def _load(engine_type: str, model_id: str, unit: dict, env=None) -> str:
    del engine_type, model_id, env
    _fail_on_load(unit)
    getattr(inference_worker, "_ENGINES")[unit["id"]] = ScriptedEngine(unit)
    return unit["id"]


def worker_main(conn) -> None:
    """The service's own worker with only the model load replaced."""
    setattr(inference_worker, "_load_model", _load)
    setattr(vad, "decode_audio", _read_wav)
    inference_worker.worker_main(conn)
