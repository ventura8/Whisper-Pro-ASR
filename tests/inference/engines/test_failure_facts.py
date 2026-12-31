"""A recovered worker failure says what failed, and nothing about the user's files."""

from unittest.mock import Mock

import pytest

from modules.inference.engines import engine_recovery, worker_channel, worker_errors
from modules.monitoring import error_reporting, handled
from tests.inference.engines import worker_fixtures


@pytest.fixture(name="sdk")
def _sdk(monkeypatch: pytest.MonkeyPatch) -> Mock:
    client = Mock()
    monkeypatch.setitem(error_reporting._STATE, "sdk", client)
    monkeypatch.setattr(handled, "_LAST", {})
    return client


@pytest.mark.parametrize(
    ("error", "facts"),
    [
        (
            worker_errors.WorkerTimedOut("INTEL-WHISPER worker worker timed out after 600.0s during 'detect_language_batch'"),
            {"failed_command": "detect_language_batch", "silent_sec": "600.0"},
        ),
        (
            worker_errors.WorkerDied("ASR died during 'transcribe' (killed by signal 9): pipe closed"),
            {"failed_command": "transcribe", "killed_by_signal": "9"},
        ),
        (worker_errors.WorkerDied("ASR died during 'load_model' (exit code 1): x"), {"failed_command": "load_model", "exit_code": "1"}),
        (worker_errors.WorkerReportedError("clFinish, error code: -5 CL_OUT_OF_RESOURCES"), {"failure": "CL_OUT_OF_RESOURCES"}),
        (worker_errors.WorkerReportedError("cannot open /films/secret.mkv during 'secret'"), {"failure": "other"}),
    ],
)
def test_facts_are_fixed_words_and_numbers(error: Exception, facts: dict[str, str]) -> None:
    """The worker's own message can name files, so only a known phrase of it is told."""
    assert worker_errors.failure_facts(error) == facts


@pytest.mark.parametrize(
    ("limit", "told"),
    [(0.5, "0.5"), (1e-05, "1e-05"), (1e22, "1e+22"), (1800, "1800"), ("1" * 24, "1" * 24), ("1" * 25, None), ("12 private", None)],
)
def test_the_silent_time_is_whole_or_absent(limit: float | str, told: str | None) -> None:
    """A part of the number would misstate the limit the operator set."""
    error = worker_errors.WorkerTimedOut(f"W worker timed out after {limit}s during 'transcribe'")
    assert worker_errors.failure_facts(error).get("silent_sec") == told


def test_a_worker_that_really_died_is_described() -> None:
    """The patterns follow the channel's messages. This fails if their wording changes."""
    channel = worker_channel.WorkerChannel(worker_fixtures.worker_main, name="asr-worker", log_tag="ASR", call_timeout_sec=15)
    try:
        with pytest.raises(worker_errors.WorkerDied) as caught:
            channel.call("die")
    finally:
        channel.shutdown()
    facts = worker_errors.failure_facts(caught.value)
    assert facts == {"failed_command": "die", "exit_code": "1"}


def test_a_worker_that_really_hung_is_described() -> None:
    """The same for the deadline."""
    channel = worker_channel.WorkerChannel(
        worker_fixtures.worker_main, name="asr-worker", log_tag="ASR", call_timeout_sec=15, command_timeouts={"count": 1}
    )
    try:
        assert channel.call("echo", value=1)["echo"] == 1  # started, so the second below is all silence
        with pytest.raises(worker_errors.WorkerTimedOut) as caught:
            list(channel.stream("count", total=1, delay=60))
    finally:
        channel.shutdown()
    assert worker_errors.failure_facts(caught.value) == {"failed_command": "count", "silent_sec": "1"}


@pytest.mark.parametrize(("step", "stage"), [("_on_fresh_worker", "engine.worker_retry"), ("_on_cpu", "engine.cpu_retry")])
def test_each_recovery_step_reports_the_facts(sdk: Mock, step: str, stage: str) -> None:
    """The report keeps its grouping: the facts are tags only."""
    engine = Mock(engine_type="INTEL-WHISPER", unit={"id": "GPU"})
    error = worker_errors.WorkerTimedOut("W worker timed out after 600.0s during 'detect_language'")
    assert getattr(engine_recovery, step)(engine, error)
    event = sdk.capture_event.call_args.args[0]
    assert event["fingerprint"] == ["handled", stage, "WorkerTimedOut"]
    assert event["tags"]["failed_command"] == "detect_language"
    assert event["tags"]["silent_sec"] == "600.0"
    assert event["tags"]["fallback_stage"] == stage
