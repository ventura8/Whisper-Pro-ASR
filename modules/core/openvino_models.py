"""Which OpenVINO export INTEL-WHISPER loads for an ``ASR_MODEL``, and where it is cached.

``ASR_MODEL`` names Whisper weights in whatever form the operator knows them: a size
(``small``), a CTranslate2 repository (``Systran/faster-whisper-small``), an OpenVINO export
(``OpenVINO/whisper-small-int8-ov``) or a local directory. OpenVINO GenAI opens only a local
directory holding the IR. The name used to reach it unchanged, so every custom model failed
with ``Could not open "small/openvino_encoder_model.xml"`` while the large-v3 export nobody
had asked for was downloaded beside it.
"""

from __future__ import annotations

import hashlib
import os
import re

DEFAULT_REPO = "OpenVINO/whisper-large-v3-fp16-ov"

#: The official exports holding every size, so a size name can be answered without the network.
_SIZES = frozenset(
    ("tiny", "tiny.en", "base", "base.en", "small", "small.en", "medium", "medium.en", "large-v2", "large-v3", "large-v3-turbo")
)
_DISTIL_SIZES = frozenset(("large-v2", "large-v3"))
_ALIASES = {"large": "large-v3", "turbo": "large-v3-turbo"}

#: Publishers whose ``whisper-<size>`` repositories are plain conversions of OpenAI's weights.
#: Anyone else's may be a fine-tune, and swapping one for the stock model would go unnoticed.
_STOCK_OWNERS = frozenset(("systran", "guillaumekln", "openai", "mobiuslabsgmbh", "deepdml", "distil-whisper"))
_STOCK_NAME = re.compile(r"^(?:faster-)?(?P<distil>distil-)?(?:whisper-)?(?P<size>[a-z0-9.-]+?)(?:-ct2)?$")
_SAFE_NAME = re.compile(r"^[A-Za-z0-9._-]+$")


def is_local(model: str) -> bool:
    """Whether ``model`` is the operator's own directory: used as it is, never downloaded over."""
    return os.path.isabs(model) or model.startswith(".") or os.path.isdir(model)


def repo_for(model: str) -> str:
    """The OpenVINO repository holding ``model``. A repository we cannot translate is taken at its word."""
    owner, _, name = model.rpartition("/")
    if owner and owner.lower() not in _STOCK_OWNERS:
        return model
    return _official_repo(name.lower()) or model


def _official_repo(name: str) -> str | None:
    match = _STOCK_NAME.match(name)
    if match is None:
        return None
    size = _ALIASES.get(match["size"], match["size"])
    distil = match["distil"] or ""
    if size not in (_DISTIL_SIZES if distil else _SIZES):
        return None
    return f"OpenVINO/{distil}whisper-{size}-fp16-ov"


def model_dir(default_dir: str, model: str) -> str:
    """The directory INTEL-WHISPER loads ``model`` from.

    One directory per export, so that switching models never purges the default large-v3 or
    leaves one model's files under another's name.
    """
    if is_local(model):
        return model
    repo = repo_for(model)
    if repo == DEFAULT_REPO:
        return default_dir
    return f"{default_dir.rstrip('/')}-{_directory_suffix(repo)}"


def _directory_suffix(repo: str) -> str:
    """The export's own name when it is an official one, else a digest: a repository path is never embedded."""
    owner, _, name = repo.partition("/")
    if owner == "OpenVINO" and _SAFE_NAME.match(name):
        return name
    return f"repo-{hashlib.sha256(repo.encode()).hexdigest()[:24]}"
