"""Verify Docker cache routing independently of network access or actual model downloads."""

import os
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import pytest

from modules.core import hf_cache

_KEYS = ("HF_HUB_CACHE", "HF_XET_CACHE", "HUGGINGFACE_HUB_CACHE", "HF_TOKEN_PATH")


@pytest.fixture(name="home")
def docker_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Model the default Docker mount in a private test directory."""
    home = tmp_path / "huggingface"
    monkeypatch.setattr(hf_cache, "_DOCKER_HOME", home)
    monkeypatch.setenv("HF_HOME", str(home))
    for key in _KEYS:
        monkeypatch.setenv(key, "reset")
        monkeypatch.delenv(key)
    return home


def test_missing_children_under_writable_parent_stay_untouched(home: Path) -> None:
    """First run should not create shared folders ahead of the actual downloader."""
    hf_cache.configure_download_caches(str(home.parent))
    assert not list(home.parent.iterdir())
    assert all(key not in os.environ for key in _KEYS)


@pytest.mark.parametrize(("name", "other"), [("hub", "xet"), ("xet", "hub")])
def test_unusable_nested_cache_redirects_independently(home: Path, name: str, other: str) -> None:
    """An obstruction in one cache leaves the other cache and credentials in place."""
    home.mkdir()
    (home / name).write_text("obstruction", encoding="utf-8")
    (home / "token").write_text("unchanged", encoding="utf-8")
    hf_cache.configure_download_caches(str(home.parent))
    target = Path(os.environ[f"HF_{name.upper()}_CACHE"])
    assert target.parent == home.parent
    assert target.stat().st_mode & 0o777 == 0o700
    assert f"HF_{other.upper()}_CACHE" not in os.environ
    assert (Path(os.environ["HF_HOME"]) / "token").read_text(encoding="utf-8") == "unchanged"


@pytest.mark.parametrize("key", ["HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE"])
def test_explicit_caches_are_untouched(home: Path, key: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Both the new and legacy Hub cache overrides must remain authoritative."""
    home.touch()
    monkeypatch.setenv(key, "custom-hub")
    monkeypatch.setenv("HF_XET_CACHE", "custom-xet")
    monkeypatch.setenv("HF_TOKEN_PATH", str(home.parent / "no-login"))
    hf_cache.configure_download_caches(str(home.parent))
    assert os.environ[key] == "custom-hub"
    assert os.environ["HF_XET_CACHE"] == "custom-xet"
    assert os.environ.get("HF_HUB_CACHE", "custom-hub") == "custom-hub"
    assert list(home.parent.iterdir()) == [home]


def test_custom_home_stays_untouched(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Do not relocate custom installations or operator-managed mounts."""
    home.touch()
    monkeypatch.setenv("HF_HOME", str(home.parent / "custom"))
    hf_cache.configure_download_caches(str(home.parent))
    assert all(key not in os.environ for key in _KEYS)


def test_reject_symlink_and_clean_last_resort_cache(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A pre-existing link must not route downloads to someone else's cache."""
    home.touch()
    monkeypatch.setenv("HF_XET_CACHE", "custom-xet")
    alias = home.parent / f".whisper-hf-{os.getuid()}-hub"
    alias.symlink_to(home.parent)
    with ExitStack() as lifetime:
        monkeypatch.setattr(hf_cache, "_CACHE_LIFETIME", lifetime)
        hf_cache.configure_download_caches(str(home.parent))
        target = Path(os.environ["HF_HUB_CACHE"])
        assert target.is_dir()
        assert target != alias
    assert not target.exists()
    assert alias.is_symlink()


def _simulate_denial_for_root(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Root bypasses the mode bits. The non-root run exercises the actual permission probe."""
    if os.getuid() == 0:
        probe = hf_cache.is_path_writable
        monkeypatch.setattr(hf_cache, "is_path_writable", lambda path: Path(path) != home and probe(path))


def test_nonroot_cannot_write_host_owned_mount(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise mode bits with a real unprivileged user in the Docker test image."""
    home.mkdir(mode=0o555)
    try:
        _simulate_denial_for_root(home, monkeypatch)
        monkeypatch.setenv("HF_HUB_CACHE", "custom-hub")
        hf_cache.configure_download_caches(str(home.parent))
        target = Path(os.environ["HF_XET_CACHE"])
        assert target.stat().st_uid == os.getuid()
        assert hf_cache.is_path_writable(str(target))
        assert os.environ["HF_HUB_CACHE"] == "custom-hub"
    finally:
        home.chmod(0o700)


def _block_reading(path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Make ``path`` unreadable, also for root, which bypasses the mode bits."""
    path.chmod(0)
    if os.getuid() == 0:
        original = Path.open

        def denied(self: Path, *args: Any, **kwargs: Any) -> Any:
            if self == path:
                raise PermissionError(13, "Permission denied", str(self))
            return original(self, *args, **kwargs)

        monkeypatch.setattr(Path, "open", denied)


@pytest.mark.parametrize("explicit", [False, True], ids=["default", "explicit"])
def test_a_login_this_user_may_not_read_is_bypassed(home: Path, monkeypatch: pytest.MonkeyPatch, explicit: bool) -> None:
    """It failed every download, also of public models. The Hub accepts a login that is not there."""
    home.mkdir()
    token = home / "token"
    token.write_text("someone else's", encoding="utf-8")
    if explicit:
        monkeypatch.setenv("HF_TOKEN_PATH", str(token))
    _block_reading(token, monkeypatch)

    hf_cache.configure_download_caches(str(home.parent))

    replacement = Path(os.environ["HF_TOKEN_PATH"])
    assert replacement.parent.stat().st_mode & 0o777 == 0o700
    assert not replacement.exists()
    assert token.exists()


def test_a_readable_login_stays_in_use(home: Path) -> None:
    """The operator's login must keep working for private models."""
    home.mkdir()
    (home / "token").write_text("mine", encoding="utf-8")
    hf_cache.configure_download_caches(str(home.parent))
    assert "HF_TOKEN_PATH" not in os.environ


def test_a_login_outside_docker_is_found_by_the_hub_rules(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Without HF_HOME the login lies in the user's cache folder. A folder in its place cannot be read either."""
    monkeypatch.delenv("HF_HOME")
    monkeypatch.setenv("XDG_CACHE_HOME", str(home.parent / "cache"))
    (home.parent / "cache" / "huggingface" / "token").mkdir(parents=True)
    hf_cache.configure_download_caches(str(home.parent))
    assert Path(os.environ["HF_TOKEN_PATH"]).parent.parent == home.parent
