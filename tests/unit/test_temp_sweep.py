"""temp_sweep: leftover tmp*.wav files are removed at startup, recent ones and other files kept."""

import asyncio
import contextvars
import logging
import os
from types import SimpleNamespace

from modules.core import temp_sweep, utils


def _file(path, size, age_sec, now):
    """Write ``size`` bytes to ``path`` and date it ``age_sec`` before ``now``."""
    path.write_bytes(b"\0" * size)
    os.utime(path, (now - age_sec, now - age_sec))
    return path


def _owned(tmp_path):
    """A dedicated service temp directory the sweep is allowed to clean."""
    path = tmp_path / "whisper"
    path.mkdir()
    temp_sweep.mark_owned(str(path))
    return path


def test_old_temp_wavs_go_and_recent_or_other_files_stay(tmp_path, caplog):
    """Only tmp*.wav and upload_* older than 6 h go; other names and recent files stay."""
    owned = _owned(tmp_path)
    now = 1_800_000_000.0
    old = _file(owned / "tmpabc123.wav", 1000, 7 * 3600, now)
    recent = _file(owned / "tmpdef456.wav", 1000, 3600, now)
    other = _file(owned / "model.bin", 1000, 9 * 3600, now)
    stem = _file(owned / "vocals.wav", 1000, 9 * 3600, now)
    with caplog.at_level(logging.INFO, logger=temp_sweep.__name__):
        assert temp_sweep.sweep([str(owned)], now=now) == (1, 1000)
    assert not old.exists()
    assert recent.exists()
    assert other.exists()
    assert stem.exists()
    assert "Removed 1 leftover temp file(s), 0.0 MB, older than 6 h." in caplog.text


def test_subdirectories_are_left_alone(tmp_path):
    """Only files directly in the temp directories; preprocessing/ and the like are not walked."""
    owned = _owned(tmp_path)
    now = 1_800_000_000.0
    sub = owned / "preprocessing"
    sub.mkdir()
    nested = _file(sub / "tmpzzz.wav", 10, 9 * 3600, now)
    assert temp_sweep.sweep([str(owned)], now=now) == (0, 0)
    assert nested.exists()


def test_the_same_directory_twice_or_missing_directories_are_fine(tmp_path):
    """TEMP_DIR and PERSISTENT_TEMP_DIR can be the same, or absent."""
    owned = _owned(tmp_path)
    now = 1_800_000_000.0
    _file(owned / "tmp1.wav", 5, 9 * 3600, now)
    assert temp_sweep.sweep([str(owned), str(owned) + "/", "", str(owned / "missing")], now=now) == (1, 5)


def test_nothing_to_remove_logs_nothing(tmp_path, caplog):
    """No log line when nothing was removed."""
    owned = _owned(tmp_path)
    with caplog.at_level(logging.INFO, logger=temp_sweep.__name__):
        assert temp_sweep.sweep([str(owned)]) == (0, 0)
    assert "leftover" not in caplog.text


def test_leftover_upload_copies_go_too(tmp_path):
    """An upload copied to disk (upload_<hex>.<ext>) that a cancelled request left."""
    owned = _owned(tmp_path)
    now = 1_800_000_000.0
    upload = _file(owned / "upload_037ff44ccd2344748c5a23be997334cb.mka", 100, 7 * 3600, now)
    assert temp_sweep.sweep([str(owned)], now=now) == (1, 100)
    assert not upload.exists()


def test_reset_inside_a_request_keeps_the_middlewares_list_and_its_entries(tmp_path):
    """The route's reset keeps the middleware's list as it is: files tracked before it stay on it."""
    earlier = tmp_path / "upload_early.mka"
    earlier.write_bytes(b"u")

    def inside_request():
        """The middleware sets its list, a file is tracked, then the route resets."""
        middleware_list = utils.RequestFileList()
        utils.REQUEST_TRACKED_FILES_VAR.set(middleware_list)
        utils.track_file(str(earlier))
        utils.THREAD_CONTEXT.reset()
        return middleware_list, utils.get_tracked_files()

    middleware_list, tracked = contextvars.copy_context().run(inside_request)
    assert tracked is middleware_list
    assert middleware_list == [str(earlier)]


def test_a_cancelled_request_still_loses_every_file_it_tracked(tmp_path):
    """Tracked before the reset (the upload) and after it (a prep file); the route is cancelled; the
    middleware's synchronous cleanup removes both."""
    before, after = tmp_path / "upload_x.mka", tmp_path / "tmpprep.wav"
    before.write_bytes(b"u")
    after.write_bytes(b"p")
    middleware_list = utils.RequestFileList()

    async def route():
        """Tracks before and after the reset, then waits until it is cancelled."""
        utils.track_file(str(before))
        utils.THREAD_CONTEXT.reset()
        utils.track_file(str(after))
        await asyncio.sleep(3600)

    async def middleware():
        """Sets the list, cancels the route, and cleans up synchronously, as the real middleware does."""
        utils.REQUEST_TRACKED_FILES_VAR.set(middleware_list)
        task = asyncio.create_task(route())
        await asyncio.sleep(0.05)
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        finally:
            utils.cleanup_tracked_files(SimpleNamespace(state=SimpleNamespace(tracked_files=middleware_list)))

    contextvars.copy_context().run(asyncio.run, middleware())
    assert not before.exists()
    assert not after.exists()


def test_reset_outside_a_request_still_starts_a_list():
    """Without the middleware (tests, workers) reset() starts a fresh plain list, as before."""

    def outside():
        """Reset with no request list in the context."""
        utils.REQUEST_TRACKED_FILES_VAR.set(None)
        utils.THREAD_CONTEXT.reset()
        return utils.REQUEST_TRACKED_FILES_VAR.get()

    assert contextvars.copy_context().run(outside) == []


def test_a_file_that_vanishes_or_cannot_be_removed_is_skipped(tmp_path, monkeypatch):
    """A file gone before its stat, or one os.remove refuses, isn't counted, and the sweep goes on."""
    owned = _owned(tmp_path)
    now = 1_000_000.0
    _file(owned / "tmpgone.wav", 1000, 7 * 3600, now)
    _file(owned / "tmpkept.wav", 2000, 7 * 3600, now)
    real_stat = os.stat

    def stat(path, *args, **kwargs):
        """Report tmpgone.wav as already removed by someone else."""
        if str(path).endswith("tmpgone.wav"):
            raise FileNotFoundError(path)
        return real_stat(path, *args, **kwargs)

    def remove(path):
        """Refuse to remove anything."""
        raise PermissionError(path)

    monkeypatch.setattr(temp_sweep.os, "stat", stat)
    monkeypatch.setattr(temp_sweep.os, "remove", remove)
    assert temp_sweep.sweep([str(owned)], now=now) == (0, 0)
    assert (owned / "tmpkept.wav").exists()


def test_a_shared_system_temp_root_is_never_swept(tmp_path, monkeypatch):
    """TEMP_DIR can be /tmp itself outside the image; other programs' tmp*.wav there stay."""
    now = 1_000_000.0
    other = _file(tmp_path / "tmpother.wav", 1000, 7 * 3600, now)
    monkeypatch.setattr(temp_sweep.tempfile, "tempdir", str(tmp_path))
    assert temp_sweep.sweep([str(tmp_path), "/tmp", "/var/tmp", "/dev/shm"], now=now) == (0, 0)
    assert other.exists()


def test_a_preexisting_shared_whisper_directory_is_not_claimed(tmp_path):
    """An existing non-empty directory named whisper is not marked or swept."""
    shared = tmp_path / "whisper"
    shared.mkdir()
    now = 1_000_000.0
    other = _file(shared / "tmpother.wav", 1000, 7 * 3600, now)
    (shared / "notes.txt").write_text("keep")
    temp_sweep.mark_owned(str(shared))
    assert not (shared / temp_sweep._OWNED_MARKER).exists()
    assert temp_sweep.sweep([str(shared)], now=now) == (0, 0)
    assert other.exists()


def test_a_preexisting_shared_model_cache_temp_is_not_claimed(tmp_path):
    """An existing non-empty model_cache/temp directory is not marked or swept."""
    shared = tmp_path / "model_cache" / "temp"
    shared.mkdir(parents=True)
    now = 1_000_000.0
    other = _file(shared / "upload_other.wav", 1000, 7 * 3600, now)
    (shared / "notes.txt").write_text("keep")
    temp_sweep.mark_owned(str(shared))
    assert not (shared / temp_sweep._OWNED_MARKER).exists()
    assert temp_sweep.sweep([str(shared)], now=now) == (0, 0)
    assert other.exists()


def test_a_shared_directory_named_whisper_is_never_swept(tmp_path):
    """A parent named whisper does not make a shared leaf directory service-owned."""
    shared = tmp_path / "whisper" / "shared"
    shared.mkdir(parents=True)
    now = 1_000_000.0
    other = _file(shared / "tmpother.wav", 1000, 7 * 3600, now)
    temp_sweep.mark_owned(str(shared))
    assert temp_sweep.sweep([str(shared)], now=now) == (0, 0)
    assert other.exists()


def test_an_unlisted_shared_directory_is_never_swept(tmp_path):
    """A configured path outside the denylist is still not service-owned."""
    shared = tmp_path / "scratch"
    shared.mkdir()
    now = 1_000_000.0
    other = _file(shared / "tmpother.wav", 1000, 7 * 3600, now)
    assert temp_sweep.sweep([str(shared)], now=now) == (0, 0)
    assert other.exists()


def test_mark_owned_survives_a_directory_listing_error(tmp_path, monkeypatch):
    """A list refusal must not abort startup; the directory stays unmarked and unswept."""
    owned = tmp_path / "whisper"
    owned.mkdir()

    def deny_listing(_path):
        raise PermissionError("listing denied")

    monkeypatch.setattr(temp_sweep.os, "listdir", deny_listing)
    temp_sweep.mark_owned(str(owned))
    assert not (owned / temp_sweep._OWNED_MARKER).exists()


def test_glob_characters_in_a_directory_name_match_only_that_directory(tmp_path):
    """/data/whisper[1] is one directory, not a pattern that also reaches /data/whisper1."""
    now = 1_000_000.0
    odd, lookalike = tmp_path / "whisper[1]", tmp_path / "whisper1"
    odd.mkdir()
    lookalike.mkdir()
    temp_sweep.mark_owned(str(odd))
    temp_sweep.mark_owned(str(lookalike))
    gone = _file(odd / "tmpa.wav", 100, 7 * 3600, now)
    kept = _file(lookalike / "tmpb.wav", 100, 7 * 3600, now)
    assert temp_sweep.sweep([str(odd)], now=now) == (1, 100)
    assert not gone.exists()
    assert kept.exists()
