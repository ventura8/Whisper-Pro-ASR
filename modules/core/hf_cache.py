"""Keep Docker's default Hub and Xet download caches writable without moving credentials."""

from __future__ import annotations

import atexit
import logging
import os
import stat
import tempfile
from contextlib import ExitStack
from pathlib import Path

from modules.core.mount_helpers import is_path_writable

logger = logging.getLogger(__name__)
_DOCKER_HOME = Path("/app/model_cache/huggingface")
# Retain a last-resort temporary cache for the service lifetime. TemporaryDirectory
# removes it at interpreter shutdown, after the download workers have finished.
_CACHE_LIFETIME = ExitStack()
atexit.register(_CACHE_LIFETIME.close)


def _can_create_cache(path: Path) -> bool:
    """Probe the closest existing parent without creating shared cache directories."""
    while not os.path.lexists(path):
        if path == path.parent:
            return False
        path = path.parent
    return is_path_writable(str(path))


def _private_directory(target: Path) -> bool:
    info = target.lstat()
    return stat.S_ISDIR(info.st_mode) and info.st_uid == os.getuid() and not info.st_mode & 0o077


def _private_cache(root: Path, name: str) -> str:
    """Reuse only a private directory owned by this runtime user."""
    target = root / f".whisper-hf-{os.getuid()}-{name}"
    try:
        target.mkdir(mode=0o700, exist_ok=True)
        if _private_directory(target) and is_path_writable(str(target)):
            return str(target.absolute())
    except OSError:
        logger.debug("Could not prepare private %s cache under the model cache", name)
    return _CACHE_LIFETIME.enter_context(tempfile.TemporaryDirectory(prefix=f"whisper-hf-{name}-", ignore_cleanup_errors=True))


def _needs_fallback(key: str, name: str) -> bool:
    if key in os.environ or (key == "HF_HUB_CACHE" and "HUGGINGFACE_HUB_CACHE" in os.environ):
        return False
    return not _can_create_cache(_DOCKER_HOME / name)


def _token_path() -> Path:
    """Where the Hub looks for a saved login, by its own rules."""
    cache = os.environ.get("XDG_CACHE_HOME") or os.path.join("~", ".cache")
    home = os.environ.get("HF_HOME") or os.path.join(cache, "huggingface")
    token = os.environ.get("HF_TOKEN_PATH") or os.path.join(home, "token")
    return Path(os.path.expandvars(os.path.expanduser(token)))


def _is_token_blocked() -> bool:
    """A missing login is fine for the Hub. One it may not read fails every download, also of public models."""
    try:
        with _token_path().open("rb"):
            return False
    except FileNotFoundError:
        return False
    except OSError:
        return True


def _bypass_blocked_token(cache_dir: str) -> None:
    """Continue without a saved login this user may not read. The file itself is left as it is."""
    if not _is_token_blocked():
        return
    logger.warning(
        "[Config] The saved Hugging Face login %s cannot be read by this user. Continuing without it; "
        "set HF_TOKEN or fix the file's owner if you need it.",
        _token_path(),
    )
    os.environ["HF_TOKEN_PATH"] = os.path.join(_private_cache(Path(cache_dir), "login"), "token")


def configure_download_caches(cache_dir: str) -> None:
    """Run before the Hub imports its environment constants. Preserve all explicit overrides that work."""
    if os.name != "posix":
        return
    _bypass_blocked_token(cache_dir)
    if os.environ.get("HF_HOME") != str(_DOCKER_HOME):
        return
    for name in ("hub", "xet"):
        key = f"HF_{name.upper()}_CACHE"
        if _needs_fallback(key, name):
            os.environ[key] = _private_cache(Path(cache_dir), name)
            logger.warning("[Config] Docker's default %s cache is not writable. Using a private fallback.", name)
