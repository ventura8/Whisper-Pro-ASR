"""
Model Download and Storage Integrity Verification Utilities.

Provides checksum verification, model structural sanity checks, corruption
detection, and automatic deletion + redownload helpers.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_CT2_BINARY = "model.bin"

# Minimum expected file sizes to detect empty/truncated model files (in bytes)
MIN_CT2_BIN_BYTES = 10 * 1024 * 1024  # 10 MB
MIN_OPENVINO_BIN_BYTES = 50 * 1024 * 1024  # 50 MB
MIN_ONNX_MODEL_BYTES = 1 * 1024 * 1024  # 1 MB
#: An external-weights file of a NeMo fp32 encoder. The real ones are 2.4-3.3 GB; anything
#: under this is a truncated download.
MIN_ONNX_DATA_BYTES = 100 * 1024 * 1024  # 100 MB

UVR_MDX_HQ3_SHA256 = "317554b07fe1ea5279a77f2b1520a41ea4b93432560c4ffd08792c30fddf9adc"


def compute_file_sha256(file_path: str | Path, chunk_size: int = 65536) -> str:
    """Compute SHA-256 hex digest of a file."""
    sha256 = hashlib.sha256()
    with open(file_path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            sha256.update(chunk)
    return sha256.hexdigest()


def verify_file_sha256(file_path: str | Path, expected_sha256: str) -> bool:
    """Verify that a file exists, is non-empty, and matches the expected SHA-256 hash."""
    path = Path(file_path)
    try:
        if not path.is_file() or path.stat().st_size == 0:
            return False
        digest = compute_file_sha256(path)
        return digest.lower() == expected_sha256.lower()
    except OSError as exc:
        logger.warning("[Integrity] Failed to compute hash for %s: %s", path, exc)
        return False


def verify_file_min_size(file_path: str | Path, min_bytes: int = 1) -> bool:
    """Check if file exists and exceeds minimum size in bytes."""
    path = Path(file_path)
    if not path.is_file():
        return False
    try:
        return path.stat().st_size >= min_bytes
    except OSError:
        return False


def _has_ct2_binary(path: Path, min_bin_bytes: int) -> bool:
    return verify_file_min_size(path / _CT2_BINARY, min_bin_bytes) or verify_file_min_size(path / "model.safetensors", min_bin_bytes)


def _ct2_problem(path: Path, min_bin_bytes: int, *, legacy: bool = False) -> str:
    """Only fixed asset names and categories may enter an integrity failure report."""
    if not path.is_dir():
        return "missing or inaccessible CT2 directory"
    if legacy:
        return _legacy_ct2_problem(path, min_bin_bytes)
    if not _has_ct2_binary(path, min_bin_bytes):
        return _ct2_weight_problem(path)
    return _ct2_config_problem(path)


def _ct2_weight_problem(path: Path) -> str:
    if (path / _CT2_BINARY).is_file() or (path / "model.safetensors").is_file():
        return "undersized or unreadable CT2 weights"
    return "missing CT2 weights"


def _legacy_ct2_problem(path: Path, min_bin_bytes: int) -> str:
    """Official 80-bin exports use vocabulary.txt and the default feature extractor."""
    if not verify_file_min_size(path / _CT2_BINARY, min_bin_bytes):
        return f"missing or undersized CT2 {_CT2_BINARY}"
    if not verify_file_min_size(path / "vocabulary.txt", 1):
        return "missing, empty or unreadable CT2 vocabulary.txt"
    return _ct2_config_problem(path, optional_preprocessor=True)


def verify_legacy_ct2_dir(dir_path: str | Path) -> bool:
    """Only for the known Systran exports with optional preprocessing metadata."""
    return not _ct2_problem(Path(dir_path), MIN_CT2_BIN_BYTES, legacy=True)


def _is_ct2_json_object(path: Path) -> bool:
    """Reject truncated downloads and non-object JSON before selecting a cached export."""
    try:
        with path.open(encoding="utf-8") as handle:
            return isinstance(json.load(handle), dict)
    except (ValueError, RecursionError):
        return False


def _ct2_metadata_names(path: Path, optional_preprocessor: bool) -> Iterator[str]:
    yield "config.json"
    if not optional_preprocessor or os.path.lexists(path / "preprocessor_config.json"):
        yield "preprocessor_config.json"
    yield "tokenizer.json"


def _ct2_config_problem(path: Path, *, optional_preprocessor: bool = False) -> str:
    for name in _ct2_metadata_names(path, optional_preprocessor):
        if not verify_file_min_size(path / name, 1):
            return f"missing, empty or unreadable CT2 {name}"
        if not _is_ct2_json_object(path / name):
            return f"invalid CT2 JSON object in {name}"
    return ""


def verify_ct2_model_dir(dir_path: str | Path, min_bin_bytes: int = MIN_CT2_BIN_BYTES) -> bool:
    """
    Verify structural and file-size integrity of a CTranslate2 (Faster-Whisper) model directory.
    Requires model.bin (or model.safetensors) and config.json / vocabulary files.
    """
    problem = _ct2_problem(Path(dir_path), min_bin_bytes)
    if problem:
        logger.warning("[Integrity] %s", problem)
    return not problem


def _ov_xml_bin_pair_valid(path: Path, prefix: str, min_bin_bytes: int) -> bool:
    xml_file = path / f"{prefix}.xml"
    bin_file = path / f"{prefix}.bin"
    # verify_file_min_size rather than is_file()/stat(): a dangling symlink or a path on a
    # dismounted volume raises OSError from stat, and this runs during provisioning where
    # the answer wanted is "not valid", not a traceback.
    if not verify_file_min_size(xml_file, 1):
        logger.warning("[Integrity] OpenVINO model missing XML file: %s", xml_file)
        return False
    if not verify_file_min_size(bin_file, min_bin_bytes):
        logger.warning("[Integrity] OpenVINO model missing/truncated BIN file: %s", bin_file)
        return False
    return True


def _ov_auxiliary_assets_valid(path: Path) -> bool:
    aux_pairs = ["openvino_tokenizer", "openvino_detokenizer"]
    for prefix in aux_pairs:
        if not (path / f"{prefix}.xml").is_file() or not verify_file_min_size(path / f"{prefix}.bin", 1):
            logger.warning("[Integrity] OpenVINO model missing tokenizer asset: %s", prefix)
            return False
    if not verify_file_min_size(path / "generation_config.json", 1):
        logger.warning("[Integrity] OpenVINO model missing generation_config.json: %s", path)
        return False
    return True


def verify_openvino_model_dir(dir_path: str | Path, min_bin_bytes: int = MIN_OPENVINO_BIN_BYTES) -> bool:
    """
    Verify structural and file-size integrity of an OpenVINO GenAI Whisper model directory.
    Requires encoder and decoder XML/BIN pairs, tokenizer/detokenizer assets, and generation_config.json.
    """
    path = Path(dir_path)
    if not path.is_dir():
        return False

    encoder_valid = _ov_xml_bin_pair_valid(path, "openvino_encoder_model", min_bin_bytes)
    decoder_valid = _ov_xml_bin_pair_valid(path, "openvino_decoder_model", min_bin_bytes)
    aux_valid = _ov_auxiliary_assets_valid(path)

    return encoder_valid and decoder_valid and aux_valid


def verify_custom_openvino_dir(dir_path: str | Path) -> bool:
    """Any OpenVINO Whisper export other than the default: whisper-tiny's encoder is 16 MB, and int4 is smaller still."""
    return verify_openvino_model_dir(dir_path, min_bin_bytes=1024 * 1024)


def verify_onnx_model_file(
    file_path: str | Path,
    min_bytes: int = MIN_ONNX_MODEL_BYTES,
    expected_sha256: str | None = None,
) -> bool:
    """Verify an ONNX model file exists, meets minimum size, and optionally matches checksum."""
    path = Path(file_path)

    if not verify_file_min_size(path, min_bytes):
        logger.warning("[Integrity] ONNX file missing or too small (%s)", path)
        return False

    if expected_sha256:
        return verify_file_sha256(path, expected_sha256)

    return True


def _min_nemo_file_bytes(name: str) -> int:
    """Smallest plausible size for one file of a NeMo ONNX export, by its kind."""
    if name.endswith(".onnx.data"):
        return MIN_ONNX_DATA_BYTES
    if name.endswith(".onnx"):
        return MIN_ONNX_MODEL_BYTES
    return 1


def verify_nemo_onnx_dir(dir_path: str | Path, required: list[str]) -> bool:
    """Whether every file onnx-asr will open is present and plausibly complete.

    ``required`` comes from nemo_catalog, which knows which files an architecture and
    quantization need. onnx-asr loads offline from an existing directory and raises on the
    first missing file, so a gap found here is a gap the engine would have hit at load.
    """
    path = Path(dir_path)
    missing = [name for name in required if not verify_file_min_size(path / name, _min_nemo_file_bytes(name))]
    if missing:
        logger.warning("[Integrity] NeMo model at %s is missing or has truncated: %s", path, ", ".join(missing))
    return not missing


def purge_corrupted_path(target_path: str | Path, description: str = "asset") -> bool:
    """Safely and recursively remove a corrupted file or directory."""
    path = Path(target_path)
    if not path.exists():
        return True

    logger.warning("[Integrity] Purging corrupted %s at %s...", description, path)
    try:
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink()
        logger.info("[Integrity] Successfully removed corrupted %s: %s", description, path)
        return True
    except OSError as exc:
        logger.exception("[Integrity] Failed to remove corrupted %s at %s: %s", description, path, exc)
        return False


_VALIDATION_ERRORS = (Exception,)


def _discard_partial_download(target: str | Path, validator: Callable[[str | Path], bool], description: str) -> None:
    """Keep indeterminate output and never replace the original download exception."""
    try:
        if Path(target).exists() and validator(target) is False:
            purge_corrupted_path(target, description)
    except _VALIDATION_ERRORS as exc:
        logger.warning("[Integrity] Could not verify interrupted %s: %s", description, type(exc).__name__)


def _validation_problem(validator: Callable[[str | Path], bool], target: str | Path) -> str:
    if validator(target):
        return ""
    if validator is verify_ct2_model_dir:
        # Another writer may have finished provisioning between the two checks.
        return _ct2_problem(Path(target), MIN_CT2_BIN_BYTES)
    if validator is verify_legacy_ct2_dir:
        return _ct2_problem(Path(target), MIN_CT2_BIN_BYTES, legacy=True)
    return "asset failed validation"


def _execute_download_attempt(
    download_fn: Callable[[], Any],
    validator_fn: Callable[[str | Path], bool],
    target_path: str | Path,
    description: str,
    *,
    attempt: int,
    max_retries: int,
) -> tuple[str, Exception | None] | None:
    logger.info("[Integrity] Attempt %d/%d: downloading/loading %s...", attempt, max_retries, description)
    downloaded = False
    try:
        download_fn()
        downloaded = True
        reason = _validation_problem(validator_fn, target_path)
        if not reason:
            logger.info("[Integrity] Validation succeeded for %s on attempt %d.", description, attempt)
            return None
    except (RuntimeError, ValueError, OSError, EOFError, ImportError, TypeError, KeyError) as exc:
        # A transport or validator exception is not evidence that the cached bytes
        # are corrupt. Leave them available for a resumable download or inspection.
        if not downloaded and attempt == max_retries:
            _discard_partial_download(target_path, validator_fn, description)
        logger.warning("[Integrity] Attempt %d for %s raised %s", attempt, description, type(exc).__name__)
        return type(exc).__name__, exc

    logger.warning("[Integrity] Validation failed for %s after attempt %d: %s", description, attempt, reason)
    purge_corrupted_path(target_path, description)
    return reason, None


def _reuse_cached_asset(path: Path, validator: Callable[[str | Path], bool], description: str) -> bool:
    """Only a completed negative validation permits replacing an existing asset."""
    if not path.exists():
        return False
    if validator(path):
        logger.info("[Integrity] %s already exists and passed integrity verification.", description)
        return True
    logger.warning("[Integrity] Existing %s failed integrity check; purging and redownloading.", description)
    purge_corrupted_path(path, description)
    return False


def download_with_integrity_retry(
    download_fn: Callable[[], Any],
    validator_fn: Callable[[str | Path], bool],
    target_path: str | Path,
    max_retries: int = 2,
    description: str = "model",
) -> bool:
    """
    Execute a download function with automatic validation, corruption purge, and retry.

    Note: `max_retries` represents the total number of download and validation attempts
    (e.g., `max_retries=2` executes up to two total attempts).
    """

    # Initial check: if already present and valid, skip download
    try:
        if _reuse_cached_asset(Path(target_path), validator_fn, description):
            return True
    except OSError:
        logger.exception("[Integrity] Cannot inspect cached %s; preserving existing files", description)
        return False

    failure: tuple[str, Exception | None] | None = ("no attempts configured", None)
    for attempt in range(1, max_retries + 1):
        failure = _execute_download_attempt(download_fn, validator_fn, target_path, description, attempt=attempt, max_retries=max_retries)
        if failure is None:
            return True

    reason, error = failure
    logger.error("[Integrity] All %d attempts failed for %s: %s", max_retries, description, reason, exc_info=error)
    return False
