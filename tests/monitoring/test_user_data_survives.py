"""Hard rule (AGENTS.md): the task history and the statistics are never lost."""

import contextlib
import errno
import json
import os
import threading

import pytest

from modules.core import utils_helpers
from modules.monitoring import history_manager, io_utils, telemetry_manager

STATS = {"system": {"cpu_percent": 1, "app_cpu_percent": 1, "memory_percent": 1, "app_memory_gb": 1}, "telemetry": {}}


@pytest.fixture(name="state")
def _state(monkeypatch, tmp_path):
    """A state directory of its own, with empty caches as after a restart."""
    monkeypatch.setattr(history_manager, "HISTORY_FILE", str(tmp_path / "task_history.json"))
    monkeypatch.setattr(history_manager, "ANALYTICS_FILE", str(tmp_path / "analytics_stats.json"))
    monkeypatch.setattr(history_manager, "LEGACY_HISTORY_FILES", [])
    monkeypatch.setattr(history_manager, "LEGACY_ANALYTICS_FILES", [])
    monkeypatch.setattr(history_manager, "HISTORY_CACHE", [])
    monkeypatch.setattr(history_manager, "ANALYTICS_CACHE", None)
    monkeypatch.setattr(history_manager, "UNCOUNTED", [])
    monkeypatch.setattr(telemetry_manager, "TELEMETRY_FILE", str(tmp_path / "telemetry_history.json"))
    monkeypatch.setattr(telemetry_manager.config, "STATE_DIR", str(tmp_path))
    return tmp_path


def _kept(state, name):
    return [path.read_text(encoding="utf-8") for path in state.glob(f"{name}.damaged-*")]


def _unreadable(monkeypatch):
    def refuse(*_args, **_kwargs):
        raise PermissionError("no access")

    monkeypatch.setattr(io_utils.json, "load", refuse)


@pytest.mark.parametrize("content", ['[{"task_id": "old"', '{"task_id": "old"}'])
def test_a_damaged_history_is_kept_when_the_next_task_is_saved(state, content):
    """Cut short, or valid JSON of the wrong shape."""
    (state / "task_history.json").write_text(content, encoding="utf-8")
    history_manager.ensure_loaded()
    history_manager.HISTORY_CACHE.append({"task_id": "new"})
    history_manager.flush_history()
    assert _kept(state, "task_history.json") == [content]
    assert json.loads((state / "task_history.json").read_text(encoding="utf-8")) == [{"task_id": "new"}]


def test_damaged_statistics_are_kept(state):
    (state / "analytics_stats.json").write_text('{"2026-12-01": {"coun', encoding="utf-8")
    history_manager.ensure_analytics_loaded()
    history_manager.update_analytics({"status": "completed", "video_duration": 5})
    assert _kept(state, "analytics_stats.json") == ['{"2026-12-01": {"coun']


def test_damaged_telemetry_is_kept(state):
    (state / "telemetry_history.json").write_text("[1", encoding="utf-8")
    telemetry_manager.record_snapshot(STATS)
    assert _kept(state, "telemetry_history.json") == ["[1"]


def test_an_unreadable_file_is_never_saved_over(state, monkeypatch):
    """It may be fine and readable again in a moment."""
    for name in ("task_history.json", "telemetry_history.json"):
        (state / name).write_text('[{"task_id": "old"}]', encoding="utf-8")
    with monkeypatch.context() as patch:
        _unreadable(patch)
        history_manager.ensure_loaded()
        history_manager.HISTORY_CACHE.append({"task_id": "new"})
        history_manager.flush_history()
        assert not telemetry_manager.get_telemetry_history()
        with pytest.raises(PermissionError):
            telemetry_manager.record_snapshot(STATS)
    assert (state / "telemetry_history.json").read_text(encoding="utf-8") == '[{"task_id": "old"}]'
    history_manager.flush_history()
    saved = json.loads((state / "task_history.json").read_text(encoding="utf-8"))
    assert [task["task_id"] for task in saved] == ["new", "old"]


def test_the_log_cleanup_leaves_them_alone(state, monkeypatch):
    """GitHub #86."""
    names = {"task_history.json", "analytics_stats.json", "telemetry_history.json", "task_history.json.damaged-1"}
    for name in names:
        (state / name).write_text("[]", encoding="utf-8")
    monkeypatch.setattr(utils_helpers.time, "time", lambda: 4e9)
    utils_helpers.cleanup_old_logs(str(state), days=1)
    assert {path.name for path in state.iterdir()} == names


def test_clearing_the_history_also_clears_the_kept_copies(state):
    """The user asked for it to be gone."""
    (state / "task_history.json").write_text("[", encoding="utf-8")
    history_manager.flush_history()
    history_manager.clear_history()
    assert not list(state.glob("task_history.json*"))


def test_clearing_the_telemetry_also_clears_the_kept_copies(state):
    (state / "telemetry_history.json").write_text("[1", encoding="utf-8")
    telemetry_manager.record_snapshot(STATS)
    telemetry_manager.clear_telemetry_history()
    assert not list(state.glob("telemetry_history.json*"))


def test_a_good_file_saved_meanwhile_is_not_moved_aside(state, monkeypatch):
    """Another thread repairs the file between this one's read and its decision."""
    path = state / "task_history.json"
    path.write_text("[", encoding="utf-8")
    keep = io_utils.keep_damaged

    def saved_first(target, version=None):
        if version is not None and path.read_text(encoding="utf-8") == "[":
            keep(target)
            io_utils.save_json(target, [{"task_id": "new"}])
        return keep(target, version)

    monkeypatch.setattr(io_utils, "keep_damaged", saved_first)
    assert io_utils.load_json_list_file(str(path), owned=True) == [{"task_id": "new"}]
    assert _kept(state, "task_history.json") == ["["]


def test_statistics_answer_when_the_damaged_file_cannot_be_moved(state, monkeypatch):
    """A read-only directory: the dashboard still works, and no save replaces the damaged file."""
    path = state / "analytics_stats.json"
    path.write_text("{", encoding="utf-8")
    monkeypatch.setattr(io_utils, "_NOT_KEPT_YET", set())
    with monkeypatch.context() as patch:

        def refuse(*_args):
            raise PermissionError("read-only")

        patch.setattr(io_utils.os, "replace", refuse)
        history_manager.ensure_analytics_loaded()
        assert history_manager.ANALYTICS_CACHE is not None
    assert path.read_text(encoding="utf-8") == "{"
    history_manager.update_analytics({"status": "completed", "video_duration": 5})
    assert _kept(state, "analytics_stats.json") == ["{"]


def test_the_temporary_cleanup_does_not_follow_a_link(state, monkeypatch, tmp_path):
    history = state / "task_history.json"
    history.write_text("[]", encoding="utf-8")
    temporary = tmp_path / "temporary"
    temporary.mkdir()
    (temporary / "preprocessing").symlink_to(state, target_is_directory=True)
    monkeypatch.setattr(utils_helpers.config, "get_temp_dir", lambda: str(temporary))
    utils_helpers.purge_temporary_assets()
    assert history.exists()


def test_a_log_directory_that_cannot_be_listed_does_not_stop_the_service(state, monkeypatch, caplog):
    def refuse(_directory):
        raise PermissionError("not listable")

    monkeypatch.setattr(utils_helpers.os, "listdir", refuse)
    utils_helpers.cleanup_old_logs(str(state))
    assert "not cleaned up" in caplog.text


def test_unreadable_statistics_are_kept_and_the_task_is_counted_later(state, monkeypatch):
    """A share that is briefly away: the totals come back, with what finished meanwhile."""
    history_manager.update_analytics({"status": "completed", "video_duration": 5})
    monkeypatch.setattr(history_manager, "ANALYTICS_CACHE", None)
    with monkeypatch.context() as patch:

        def refuse(*_args):
            raise PermissionError("no access")

        patch.setattr(io_utils, "_parsed", refuse)
        history_manager.update_analytics({"status": "completed", "video_duration": 7})
        assert history_manager.get_analytics_data()["daily"] == {}
    assert not _kept(state, "analytics_stats.json")
    history_manager.update_analytics({"status": "completed", "video_duration": 11})
    stored = json.loads((state / "analytics_stats.json").read_text(encoding="utf-8"))
    assert [(day["count"], day["duration"]) for day in stored.values() if isinstance(day, dict)] == [(3, 23.0)]


def test_a_kept_copy_that_cannot_be_deleted_does_not_bring_the_history_back(state, monkeypatch):
    (state / "task_history.json").write_text('[{"task_id": "old"}]', encoding="utf-8")

    def refuse(_path):
        raise PermissionError("no access")

    monkeypatch.setattr(io_utils, "remove_damaged", refuse)
    with pytest.raises(PermissionError):
        history_manager.clear_history()
    assert not (state / "task_history.json").exists()


def test_a_slow_first_read_does_not_drop_a_task_that_finishes_meanwhile(state, monkeypatch):
    """The reader found nothing on disk, and must not put that over the task added since."""
    reading, finished = threading.Event(), threading.Event()
    load = getattr(history_manager, "_load_history_cache_from_disk")

    def slow_load():
        found = load()
        if threading.current_thread() is reader:
            reading.set()
            finished.wait(0.5)
        return found

    def finish_a_task():
        history_manager.log_completed_task({"task_id": "new", "result": {}})
        finished.set()

    monkeypatch.setattr(history_manager, "_load_history_cache_from_disk", slow_load)
    reader = threading.Thread(target=history_manager.ensure_loaded)
    writer = threading.Thread(target=finish_a_task)
    reader.start()
    assert reading.wait(5)
    writer.start()
    for thread in (reader, writer):
        thread.join(5)
    assert [task["task_id"] for task in history_manager.HISTORY_CACHE] == ["new"]
    assert [task["task_id"] for task in json.loads((state / "task_history.json").read_text(encoding="utf-8"))] == ["new"]


def test_a_failing_disk_is_not_a_missing_file(state, monkeypatch):
    """os.path.exists says "no" to both, and the next save would then start from nothing."""
    path = state / "task_history.json"
    path.write_text('[{"task_id": "old"}]', encoding="utf-8")
    with monkeypatch.context() as patch:

        def fail(*_args, **_kwargs):
            raise OSError("I/O error")

        patch.setattr(io_utils.os, "stat", fail)
        patch.setattr(io_utils, "_parsed", fail)
        history_manager.log_completed_task({"task_id": "new", "result": {}})
    assert json.loads(path.read_text(encoding="utf-8")) == [{"task_id": "old"}]
    history_manager.flush_history()
    assert [task["task_id"] for task in json.loads(path.read_text(encoding="utf-8"))] == ["new", "old"]


def test_an_upgrade_counts_the_first_finished_task_once(state):
    """Statistics in the old format are rebuilt from the history."""
    (state / "analytics_stats.json").write_text("{}", encoding="utf-8")
    history_manager.log_completed_task({"task_id": "new", "status": "completed", "result": {}, "video_duration": 5})
    stored = json.loads((state / "analytics_stats.json").read_text(encoding="utf-8"))
    assert [day["count"] for day in stored.values() if isinstance(day, dict)] == [1]


def _unreadable_statistics(monkeypatch, *durations):
    """Finish tasks while the statistics file cannot be read."""
    with monkeypatch.context() as patch:

        def refuse(*_args):
            raise PermissionError("no access")

        patch.setattr(io_utils, "load_json_dict_file", lambda *_args, **_kwargs: refuse())
        for number, duration in enumerate(durations):
            history_manager.log_completed_task({"task_id": f"w{number}", "status": "completed", "result": {}, "video_duration": duration})


def _counted(state):
    stored = json.loads((state / "analytics_stats.json").read_text(encoding="utf-8"))
    return [(day["count"], day["duration"]) for day in stored.values() if isinstance(day, dict)]


def test_waiting_tasks_are_counted_as_soon_as_the_statistics_are_read(state, monkeypatch):
    """Looking at the dashboard is enough, and it is saved, so a restart cannot lose them."""
    (state / "analytics_stats.json").write_text('{"__schema_version__": 2}', encoding="utf-8")
    _unreadable_statistics(monkeypatch, 7)
    history_manager.get_analytics_data()
    assert _counted(state) == [(1, 7.0)]


def test_waiting_tasks_are_not_counted_again_after_a_rebuild(state, monkeypatch):
    (state / "analytics_stats.json").write_text("{}", encoding="utf-8")
    _unreadable_statistics(monkeypatch, 7)
    history_manager.log_completed_task({"task_id": "b", "status": "completed", "result": {}, "video_duration": 5})
    assert _counted(state) == [(2, 12.0)]


def test_waiting_tasks_are_counted_after_the_history_was_cleared(state, monkeypatch):
    """Clearing the history does not clear the statistics."""
    (state / "analytics_stats.json").write_text("{}", encoding="utf-8")
    _unreadable_statistics(monkeypatch, 7)
    history_manager.clear_history()
    history_manager.get_analytics_data()
    assert _counted(state) == [(1, 7.0)]


def test_waiting_tasks_past_the_history_limit_are_counted(state, monkeypatch):
    (state / "analytics_stats.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(history_manager, "MAX_HISTORY_DISK", 2)
    _unreadable_statistics(monkeypatch, 1, 2, 3, 4)
    history_manager.get_analytics_data()
    assert _counted(state) == [(4, 10.0)]


def test_statistics_that_cannot_be_prepared_do_not_cost_the_task(state, monkeypatch):
    def fail(_module):
        raise TypeError("bad entry")

    (state / "analytics_stats.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(history_manager, "_rebuild_and_persist_analytics", fail)
    history_manager.log_completed_task({"task_id": "new", "status": "completed", "result": {}})
    assert [task["task_id"] for task in json.loads((state / "task_history.json").read_text(encoding="utf-8"))] == ["new"]


def test_an_old_task_without_a_duration_does_not_stop_the_rebuild(state):
    (state / "analytics_stats.json").write_text("{}", encoding="utf-8")
    old = {"task_id": "old", "status": "completed", "completed_at": "2026-12-01 10:00:00", "video_duration": None}
    (state / "task_history.json").write_text(json.dumps([old]), encoding="utf-8")
    history_manager.ensure_analytics_loaded()
    assert _counted(state) == [(1, 0.0)]


def test_kept_copies_that_cannot_be_listed_are_not_reported_as_deleted(state, monkeypatch):
    def refuse(_directory):
        raise PermissionError("not listable")

    monkeypatch.setattr(io_utils.os, "listdir", refuse)
    with pytest.raises(PermissionError):
        io_utils.remove_damaged(str(state / "task_history.json"))


def test_a_damaged_history_is_not_replaced_by_an_older_one(state, monkeypatch):
    """The file from before the move to STATE_DIR was imported once, long ago."""
    legacy = state / "legacy.json"
    legacy.write_text('[{"task_id": "ancient"}]', encoding="utf-8")
    monkeypatch.setattr(history_manager, "LEGACY_HISTORY_FILES", [str(legacy)])
    (state / "task_history.json").write_text("[", encoding="utf-8")
    assert history_manager.get_history() == []
    assert history_manager.get_history() == []


def test_both_renames_reach_the_disk_in_order(state, monkeypatch):
    """The damaged copy first: a power cut between the two must not lose it."""
    steps = []
    replace, sync = os.replace, io_utils._sync_directory
    monkeypatch.setattr(io_utils.os, "replace", lambda old, new: (steps.append(os.path.basename(new)[:21]), replace(old, new)))
    monkeypatch.setattr(io_utils, "_sync_directory", lambda folder: (steps.append("sync"), sync(folder)))
    path = state / "history.json"
    path.write_text("[", encoding="utf-8")
    assert io_utils.keep_damaged(str(path))
    io_utils.save_json(str(path), [])
    assert steps == ["history.json.damaged-", "sync", "history.json", "sync"]


@pytest.mark.parametrize("code, raised", [(errno.EIO, True), (errno.ENOSPC, True), (errno.EINVAL, False), (errno.EACCES, False)])
def test_only_a_system_without_directory_sync_is_excused(state, monkeypatch, code, raised):
    def fail(_handle):
        raise OSError(code, "sync")

    monkeypatch.setattr(io_utils.os, "fsync", fail)
    with pytest.raises(OSError) if raised else contextlib.nullcontext():
        io_utils._sync_directory(str(state))


def _saved_ids(state):
    return {task["task_id"] for task in json.loads((state / "task_history.json").read_text(encoding="utf-8"))}


def test_tasks_that_finish_together_are_all_saved(state, caplog):
    """v1.6.4 let two saves share one temporary file: the second found it gone, and its task was not saved."""
    start = threading.Barrier(8)

    def finish_tasks(worker):
        start.wait()
        for number in range(10):
            history_manager.log_completed_task({"task_id": f"{worker}-{number}", "result": {}})
            history_manager.flush_history()

    workers = [threading.Thread(target=finish_tasks, args=(index,)) for index in range(8)]
    for thread in workers:
        thread.start()
    for thread in workers:
        thread.join()
    assert _saved_ids(state) == {f"{index // 10}-{index % 10}" for index in range(80)}
    assert "SSD Sync Failed" not in caplog.text
