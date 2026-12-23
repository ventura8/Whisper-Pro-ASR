"""Leases that keep the cache purges away from files a task still reads."""

import subprocess
import sys

import pytest

from modules.core import file_lease

_REMOVE = "import sys; from modules.core import file_lease; sys.exit(0 if file_lease.remove_if_unused(sys.argv[1]) else 3)"


def _remove_from_another_process(path) -> int:
    return subprocess.run([sys.executable, "-c", _REMOVE, str(path)], check=False).returncode


def test_a_lease_holds_across_processes_and_ends_with_its_scope(tmp_path):
    """The purge usually runs in the isolated preprocessing worker, not in the holder's process."""
    path = tmp_path / "vocals.wav"
    path.write_bytes(b"audio")
    with file_lease.scope() as leases:
        assert leases.hold(str(path)) == str(path)
        assert _remove_from_another_process(path) == 3
        assert path.read_bytes() == b"audio"
    assert _remove_from_another_process(path) == 0
    assert not path.exists()


def test_a_lease_ends_when_the_task_fails(tmp_path):
    """A failed task must not leave its file locked for the life of the process."""
    path = tmp_path / "vocals.wav"
    path.write_bytes(b"audio")

    def failing_task():
        with file_lease.scope() as leases:
            leases.hold(str(path))
            raise RuntimeError("decode failed")

    with pytest.raises(RuntimeError):
        failing_task()
    assert file_lease.remove_if_unused(path)


def test_a_missing_file_is_neither_leased_nor_removed(tmp_path):
    """Both are best effort: the reader reports the missing file itself."""
    path = str(tmp_path / "gone.wav")
    with file_lease.scope() as leases:
        assert leases.hold(path) == path
    assert not file_lease.remove_if_unused(path)


def test_without_flock_nothing_is_removed(tmp_path, monkeypatch):
    """Where use cannot be ruled out, a leak is the lesser harm."""

    def no_fcntl(_name):
        raise ImportError

    monkeypatch.setattr(file_lease.importlib, "import_module", no_fcntl)
    assert getattr(file_lease, "_load_fcntl")() is None
    monkeypatch.setattr(file_lease, "_FCNTL", None)
    path = tmp_path / "vocals.wav"
    path.write_bytes(b"audio")
    with file_lease.scope() as leases:
        assert leases.hold(str(path)) == str(path)
    assert not file_lease.remove_if_unused(path)
    assert path.exists()


def test_a_lease_waits_for_a_purge_that_is_running(tmp_path, monkeypatch):
    """A purge that lets the file go leaves it protected, not unleased."""
    path = tmp_path / "vocals.wav"
    path.write_bytes(b"audio")
    purge = getattr(file_lease, "_locked")(path, getattr(file_lease, "_FCNTL").LOCK_EX)
    monkeypatch.setattr(file_lease.time, "sleep", lambda _seconds: purge.close())
    with file_lease.scope() as leases:
        leases.hold(str(path))
        assert not file_lease.remove_if_unused(path)
