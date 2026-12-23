"""A random id for this installation, so reports can be counted per installation.

Reports used to carry nothing that told one installation from another, so nobody could say how
many were affected by a failure or whether a fix had reached them. The id is a random UUID made
on first use: it is derived from nothing on the machine and says nothing about it or its owner.
It lives in the state directory, so it survives restarts and updates, and deleting the file
gives the installation a new one. It is created and sent only while reporting is on.
"""

from __future__ import annotations

import logging
import os
import uuid

logger = logging.getLogger(__name__)

FILE_NAME = "installation_id"


def load(state_dir: str) -> str:
    """This installation's id, created if missing; empty when it cannot be kept.

    An id that does not survive a restart would count as a new installation each time.
    """
    if not state_dir:
        return ""
    path = os.path.join(state_dir, FILE_NAME)
    try:
        return _read(path) or _create(path)
    except OSError as exc:
        logger.warning("[Reporting] No installation id: the state directory is not usable (%s)", exc.strerror)
        return ""


def _read(path: str) -> str:
    """The saved id; empty when there is none or the file holds something else."""
    try:
        with open(path, encoding="utf-8") as handle:
            return str(uuid.UUID(handle.read(64).strip()))
    except (FileNotFoundError, ValueError):
        return ""


def _create(path: str) -> str:
    """Save a new id whole: a reader never sees half of one, and the last writer wins."""
    temporary = f"{path}.{uuid.uuid4().hex}.tmp"
    with open(temporary, "w", encoding="utf-8") as handle:
        handle.write(str(uuid.uuid4()))
    os.replace(temporary, path)
    return _read(path)
