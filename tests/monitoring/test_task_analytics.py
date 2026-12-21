"""Task analytics: one rich, non-personal task.completed per archived task."""

import time
from typing import Any

import pytest

from modules.monitoring import error_reporting, task_analytics


@pytest.fixture
def sent(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    monkeypatch.setattr(error_reporting, "is_enabled", lambda: True)
    monkeypatch.setattr(error_reporting, "capture_event", lambda name, **props: events.append((name, props)))
    return events


def _asr_task(**overrides: Any) -> dict[str, Any]:
    task = {
        "status": "completed",
        "type": "ASR",
        "endpoint": "/asr",
        "is_priority": False,
        "start_time": time.time() - 12,
        "video_duration": 60,
        "filename": "private interview.wav",
        "history_unit_type": "NVIDIA",
        "history_unit_name": "NVIDIA GeForce RTX 4090",
        "result": {
            "language": "ro",
            "language_probability": 0.987,
            "segments": [{"text": "secret words"}] * 3,
            "text": "secret words",
            "performance": {"queue_sec": 1.23, "inference_sec": 6.0},
        },
    }
    task.update(overrides)
    return task


def test_completed_asr_task_reports_speed_hardware_and_language(sent: list) -> None:
    task_analytics.report_finished(_asr_task())
    assert len(sent) == 1
    name, props = sent[0]
    assert name == "task.completed"
    assert props == {
        "task_type": "ASR",
        "endpoint": "asr",
        "priority": False,
        "unit_type": "NVIDIA",
        "unit_name": "NVIDIA GeForce RTX 4090",
        "language": "ro",
        "language_probability": 0.99,
        "segments": 3,
        "audio_sec": 60.0,
        "total_sec": pytest.approx(12.0, abs=1.0),
        "queue_sec": 1.2,
        "inference_sec": 6.0,
        "real_time_factor": 0.1,
        "end_to_end_real_time_factor": pytest.approx(0.2, abs=0.017),
    }


def test_detection_stage_times_and_elapsed_ratio(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(task_analytics.time, "time", lambda: 102.04)
    result = {"video_duration_sec": 4, "performance": {"montage_sec": 0.03, "isolation_sec": 0}}
    props = task_analytics.summary(_asr_task(type="LD", start_time=100, video_duration=0, result=result))
    assert props["montage_sec"] == 0.03
    assert props["isolation_sec"] == 0.0
    assert props["total_sec"] == 2.0
    assert props["end_to_end_real_time_factor"] == 0.51


@pytest.mark.parametrize("bad", [None, "bad", False, -1, float("nan"), float("inf"), 10**400])
def test_unmeasured_stages_are_omitted(bad: Any) -> None:
    props = task_analytics.summary(_asr_task(start_time=bad, result={"performance": {"isolation_sec": bad}}))
    assert "isolation_sec" not in props
    assert "montage_sec" not in props
    assert "end_to_end_real_time_factor" not in props


def test_no_file_names_or_text_are_sent(sent: list) -> None:
    task_analytics.report_finished(_asr_task())
    flat = repr(sent)
    assert "private interview" not in flat
    assert "secret words" not in flat


def test_language_detection_task_uses_its_detected_language(sent: list) -> None:
    task = _asr_task(type="LD", endpoint="/detectlang", is_priority=True, result={"detected_language": "de"}, video_duration=0)
    task_analytics.report_finished(task)
    props = sent[0][1]
    assert (props["endpoint"], props["language"], props["priority"]) == ("detect_language", "de", True)
    assert (props["segments"], props["real_time_factor"], props["inference_sec"]) == (0, 0.0, 0.0)
    assert "end_to_end_real_time_factor" not in props


@pytest.mark.parametrize(("result", "expected"), [({"confidence": 0.914}, 0.91), ({"language_probability": 0, "confidence": 0.9}, 0.0)])
def test_language_detection_confidence_is_reported(sent: list, result: dict, expected: float) -> None:
    task_analytics.report_finished(_asr_task(type="LD", result={"detected_language": "de", **result}))
    assert sent[0][1]["language_probability"] == expected


@pytest.mark.parametrize("endpoint", ["/history/123", "", None])
def test_unknown_endpoints_are_reported_as_other(sent: list, endpoint: Any) -> None:
    task_analytics.report_finished(_asr_task(endpoint=endpoint))
    assert sent[0][1]["endpoint"] == "other"


@pytest.mark.parametrize("bad", ["abc", None, -5, float("inf"), [1]])
def test_malformed_numbers_become_zero(sent: list, bad: Any) -> None:
    task = _asr_task(video_duration=bad, start_time=bad, result={"performance": {"inference_sec": bad}, "video_duration_sec": bad})
    task_analytics.report_finished(task)
    props = sent[0][1]
    assert props["audio_sec"] == props["inference_sec"] == props["real_time_factor"] == 0.0
    assert props["total_sec"] == 0.0  # not the seconds since 1970
    assert props["language"] == "none"


def test_missing_records_fall_back_to_placeholders_safely(sent: list) -> None:
    task_analytics.report_finished({"status": "completed", "result": "not a dict"})
    props = sent[0][1]
    assert props["total_sec"] == 0.0
    assert (props["task_type"], props["unit_type"], props["unit_name"]) == ("ASR/LD", "none", "none")


def test_live_unit_fields_are_used_before_archival(sent: list) -> None:
    task_analytics.report_finished(_asr_task(history_unit_type=None, history_unit_name=None, unit_type="CPU", unit_name="Host CPU"))
    assert (sent[0][1]["unit_type"], sent[0][1]["unit_name"]) == ("CPU", "Host CPU")


def test_failed_tasks_are_not_double_reported(sent: list) -> None:
    task_analytics.report_finished(_asr_task(status="failed"))
    assert not sent


def test_nothing_is_built_when_reporting_is_off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(error_reporting, "is_enabled", lambda: False)
    monkeypatch.setattr(task_analytics, "summary", lambda _task: pytest.fail("summary built while disabled"))
    task_analytics.report_finished(_asr_task())


@pytest.mark.parametrize(("unit_id", "expected"), [("cuda:0", "NVIDIA"), ("CPU", "CPU"), ("missing", "none")])
def test_preemption_reports_the_same_unit_type_as_completion(
    sent: list, monkeypatch: pytest.MonkeyPatch, unit_id: str, expected: str
) -> None:
    units = [{"type": "NVIDIA", "id": "cuda:0", "name": "RTX 4090"}, {"type": "CPU", "id": "CPU", "name": "Host CPU"}, "junk"]
    monkeypatch.setattr(task_analytics.config, "HARDWARE_UNITS", units)
    task_analytics.report_preempted(unit_id)
    assert sent == [("task.preempted", {"unit_type": expected})]


def test_hardware_context_lists_units_without_duplicates() -> None:
    units = [
        {"type": "NVIDIA", "id": "cuda:0", "name": "RTX 4090"},
        {"type": "NVIDIA", "id": "cuda:1", "name": "RTX 4090"},
        {"type": "CPU", "id": "CPU", "name": "Host CPU"},
        {"type": "NPU"},
        "junk",
    ]
    assert task_analytics.hardware_context(units) == {
        "hardware_units": "Host CPU, NPU, RTX 4090",
        "unit_types": "CPU,NPU,NVIDIA",
        "unit_count": 5,
    }
    assert task_analytics.hardware_context([]) == {"hardware_units": "none", "unit_types": "none", "unit_count": 0}


def test_every_emitted_event_is_catalogued() -> None:
    assert {"task.completed", "task.preempted"} <= set(error_reporting.EVENTS)


def test_init_options_hide_the_host_name(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BUILD_TARGET", "nvidia")
    options = error_reporting._init_options("dsn", "1.6.1", type("L", (), {"LoggingIntegration": staticmethod(lambda **kw: kw)}))
    assert options["server_name"] == "nvidia"
    assert options["in_app_include"] == ["modules", "whisper_pro_asr"]


def test_init_options_fall_back_to_the_image_edition(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("BUILD_TARGET", raising=False)
    monkeypatch.setenv("WHISPER_IMAGE_EDITION", "cpu")
    options = error_reporting._init_options("dsn", "1.6.3", type("L", (), {"LoggingIntegration": staticmethod(lambda **kw: kw)}))
    assert options["server_name"] == "cpu"
