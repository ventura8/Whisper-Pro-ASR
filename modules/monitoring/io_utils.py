"""Shared monitoring I/O helpers.

The task history, the statistics and the telemetry are the user's and must never be lost. A file
that cannot be parsed is moved aside instead of being treated as empty, because the next save
would replace it. A save reaches the disk before it takes the old file's place.
"""

import glob
import json
import logging
import os
import time
from typing import Any, Optional

from modules.monitoring import handled

logger = logging.getLogger(__name__)
_DAMAGED = ".damaged-"


def load_json_list_file(path: str, *, owned: bool = False) -> Optional[list[Any]]:
    """Load a JSON list from disk, returning None when missing or invalid.

    ``owned`` is for a file this service also saves. Invalid content is then kept in a copy
    beside it, and a file that exists but cannot be read raises ``OSError``: the caller must
    not save over what it could not see.
    """
    try:
        return _parsed_list(path, owned)
    except FileNotFoundError:
        return None
    except OSError as exc:
        handled.record("storage.read", exc)
        if owned:
            raise
        return None


def _parsed_list(path: str, owned: bool) -> Optional[list[Any]]:
    loaded = _parsed(path)
    if isinstance(loaded, list):
        return loaded
    if owned:
        keep_damaged(path)
    return None


def _parsed(path: str) -> Any:
    """The file's JSON, or None when it is not JSON."""
    with open(path, "r", encoding="utf-8") as f:
        try:
            return json.load(f)
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            handled.record("storage.read", exc)
            return None


def keep_damaged(path: str) -> None:
    """Move a file aside so that no later save can replace it."""
    kept = f"{path}{_DAMAGED}{time.time_ns()}"
    try:
        os.replace(path, kept)
    except FileNotFoundError:
        return
    logger.error("[Storage] %s could not be used. It is kept as %s", path, os.path.basename(kept))


def remove_damaged(path: str) -> None:
    """Delete the kept copies of ``path``, when the user clears that data."""
    for kept in glob.glob(f"{glob.escape(path)}{_DAMAGED}*"):
        os.remove(kept)


def save_json(path: str, data: Any) -> None:
    """Replace ``path`` with ``data``, whole or not at all, even across a power cut."""
    tmp_file = f"{path}.tmp"
    with open(tmp_file, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_file, path)
