"""One failure repeated on every request is reported a few times an hour, not every time."""

import pytest

from modules.monitoring import report_throttle


@pytest.fixture(name="clock")
def _clock(monkeypatch):
    """A clock the test moves."""
    now = [0.0]
    monkeypatch.setattr(report_throttle.time, "monotonic", lambda: now[0])
    return now


@pytest.fixture(name="throttle")
def _throttle(clock):
    """A throttle over a hook that changes nothing."""
    assert clock[0] == 0.0
    return report_throttle.Throttle(lambda event, _hint: event).send


def _failure(number: int, kind: str = "RuntimeError") -> dict:
    return {
        "level": "error",
        "logentry": {"formatted": f"[ASR] Error {number:08x} (HTTP 500): not provisioned"},
        "exception": {"values": [{"type": kind, "value": f"not provisioned after {number}.5s"}]},
    }


def test_repeats_are_held_back_and_counted(throttle, clock):
    """The variable parts do not make a repeat look new, and the next hour reports the volume."""
    sent = [throttle(_failure(number), None) for number in range(1, 101)]
    assert sum(event is not None for event in sent) == report_throttle.LIMIT
    clock[0] = report_throttle.WINDOW_SEC
    assert throttle(_failure(500), None)["tags"] == {"repeats_held_back": "95"}
    assert "tags" not in throttle(_failure(501), None)


def test_a_different_failure_is_still_reported(throttle):
    """A storm must not hide the next problem."""
    for number in range(20):
        throttle(_failure(number), None)
    assert throttle(_failure(1, kind="OSError"), None) is not None
    assert throttle({"message": "task.failed", "tags": {"event": "task.failed", "context": "LD"}}, None) is not None
    assert throttle({"message": "task.failed", "tags": {"event": "task.failed", "context": "ASR"}}, None) is not None


def test_memory_is_bounded(throttle, monkeypatch):
    """Endless distinct failures forget the oldest."""
    monkeypatch.setattr(report_throttle, "_MAX_KEYS", 3)
    for name in "vwxyz":
        assert throttle({"message": name}, None) is not None
    assert len(throttle.__self__._windows) == 3


def _failed_task(reason: str) -> dict:
    return {"message": "task.failed", "tags": {"event": "task.failed", "context": "ASR", "reason": reason, "device": "GPU 7"}}


def test_failed_tasks_group_by_cause(throttle):
    """One issue per cause, whatever the timestamp; the machine is not part of it."""
    paused = [throttle(_failed_task(f"ffmpeg -ss {start} -i [path]"), None)["fingerprint"] for start in ("3586.81", "12.5")]
    assert paused[0] == paused[1] == ["task.failed", "event=task.failed", "context=ASR", "reason=ffmpeg -ss # -i [path]"]
    assert throttle(_failed_task("tuple index out of range"), None)["fingerprint"] != paused[0]


def test_exceptions_keep_the_service_grouping(throttle):
    """Type and call stack say more than the text."""
    assert "fingerprint" not in throttle(_failure(1), None)


def test_a_dropped_report_stays_dropped():
    """The wrapped hook may refuse one."""
    assert report_throttle.Throttle(lambda _event, _hint: None).send({"message": "x"}, None) is None


def test_temporary_paths_do_not_make_a_repeat_look_new(clock):
    """The wrapped hook removes them, so it runs before the comparison."""
    assert clock[0] == 0.0

    def redact(event, _hint):
        return {"message": event["message"].split(" /tmp")[0]}

    send = report_throttle.Throttle(redact).send
    sent = [send({"message": f"ffmpeg failed /tmp/{name}"}, None) for name in "abcdefghij"]
    assert sum(event is not None for event in sent) == report_throttle.LIMIT


def test_the_same_text_from_another_function_is_reported(throttle):
    def failure(function):
        frames = {"frames": [{"function": function}]}
        return {"exception": {"values": [{"type": "IndexError", "value": "out of range", "stacktrace": frames}]}}

    for _ in range(report_throttle.LIMIT + 1):
        throttle(failure("decode"), None)
    assert throttle(failure("decode"), None) is None
    assert throttle(failure("align"), None) is not None
