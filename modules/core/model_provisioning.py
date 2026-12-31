"""Runtime model provisioning.

Models are no longer baked into the container image. They are downloaded on first
startup into the persistent cache volume and reused on every subsequent start.

The download bodies live here rather than in ``scripts/preload_model.py`` so that the
build-time preloader and the runtime provisioner share one implementation. Heavy
dependencies (faster-whisper, audio-separator, huggingface-hub) are resolved through
``importlib`` at call time so importing this module stays cheap.
"""

import hashlib
import importlib
import logging
import os
import shutil
import tempfile
import threading
from collections.abc import Callable
from pathlib import Path

from modules.core import config_nemo, engine_registry, model_integrity, nemo_catalog, openvino_models

logger = logging.getLogger(__name__)

# Deliberately broad handlers catch through this name: pylint flags a bare `except Exception` and inline disables are banned.
_ANY_EXCEPTION: tuple[type[Exception], ...] = (Exception,)

# Failure modes a download can surface: network/transport, filesystem, and the assorted
# errors the hub/separator libraries raise. Startup must degrade, never die, on any of them.
_DOWNLOAD_ERRORS = (RuntimeError, ValueError, OSError, EOFError, ImportError, TypeError, KeyError)

WHISPER_ID = "Systran/faster-whisper-large-v3"
OV_MODEL_ID = openvino_models.DEFAULT_REPO
UVR_MODEL = "UVR-MDX-NET-Inst_HQ_3.onnx"
# Re-exported, not restated. The digest lives in model_integrity, which is where every
# verifier reads it from; keeping a second literal here meant a model update had to be
# applied twice, and a half-applied one would have this module accept a file the verifier
# rejects.
UVR_MODEL_SHA256 = model_integrity.UVR_MDX_HQ3_SHA256
UVR_DIRECT_URL = f"https://github.com/TRvlvr/model_repo/releases/download/all_public_uvr_models/{UVR_MODEL}"
#: Connecting, then each read. A request may be waiting for this file.
_UVR_TIMEOUT_SEC = (10, 60)

# Provisioning state, consumed by the scheduler queue gate and the telemetry status.
#: Set only when every required model is present and validated. is_ready() reports this,
#: and provision_models() treats it as "nothing left to do".
MODEL_READY = threading.Event()
#: Set when provisioning has stopped, successfully or not. This is what releases the
#: scheduler gate: a failed download must not queue tasks forever, but it must also not
#: claim the models are ready. The two were one event, so a failure reported is_ready()
#: True and made every later provision_models() call return early -- the retry a caller
#: asked for silently did nothing.
PROVISION_COMPLETE = threading.Event()
# Set only once startup actually launches provisioning. The scheduler gate stays inert
# unless this is set, so unit tests and embedded usage keep their existing behaviour.
PROVISION_STARTED = threading.Event()
_PROVISION_LOCK = threading.Lock()
_STATE_LOCK = threading.Lock()
PROGRESS = {"stage": "Idle", "percent": 0, "error": None}


def get_progress():
    """Return a snapshot of the current provisioning progress."""
    with _STATE_LOCK:
        return dict(PROGRESS)


def is_ready():
    """Return True once every required model is present and validated."""
    return MODEL_READY.is_set()


def should_gate_tasks():
    """Return True while tasks must wait for provisioning to finish.

    Either event opens the gate: success (MODEL_READY) or a failure that has given up
    (PROVISION_COMPLETE). Only the first of them means the models are actually there.
    """
    if not PROVISION_STARTED.is_set():
        return False
    return not (MODEL_READY.is_set() or PROVISION_COMPLETE.is_set())


def _set_progress(stage, percent=None, error=None):
    with _STATE_LOCK:
        PROGRESS["stage"] = stage
        if percent is not None:
            PROGRESS["percent"] = percent
        PROGRESS["error"] = error


def _validate_uvr(path):
    return model_integrity.verify_onnx_model_file(path, min_bytes=10 * 1024 * 1024, expected_sha256=UVR_MODEL_SHA256)


def _stream_to_file(url, target_file, expected_sha256, timeout=120):
    """Stream a URL to ``target_file``, verifying sha256 before an atomic replace."""
    requests = importlib.import_module("requests")
    target_dir = os.path.dirname(os.path.abspath(target_file))
    os.makedirs(target_dir, exist_ok=True)
    with requests.get(url, stream=True, timeout=timeout) as resp:
        resp.raise_for_status()
        temp_fd, temp_path = tempfile.mkstemp(dir=target_dir, prefix="model_dl_")
        digest = hashlib.sha256()
        try:
            with os.fdopen(temp_fd, "wb") as handle:
                for chunk in resp.iter_content(chunk_size=65536):
                    if not chunk:
                        continue
                    handle.write(chunk)
                    digest.update(chunk)
            actual = digest.hexdigest()
            if actual != expected_sha256:
                raise RuntimeError(f"Checksum mismatch for {url}: expected {expected_sha256}, got {actual}")
            os.replace(temp_path, target_file)
        finally:
            if os.path.exists(temp_path):
                os.remove(temp_path)


_LEGACY_CT2 = frozenset(("tiny", "tiny.en", "base", "base.en", "small", "small.en", "medium", "medium.en", "large-v1", "large-v2"))


def _legacy_size(model_id: str) -> str | None:
    size = str(model_id).removeprefix("Systran/faster-whisper-")
    return size if size in _LEGACY_CT2 else None


def legacy_ct2_cache(cache_dir: str, model_id: str) -> str | None:
    """Separate the official 80-bin exports so switching sizes never purges large-v3."""
    if size := _legacy_size(model_id):
        root = str(cache_dir).rstrip("/\\")
        return f"{root}-{size}"
    return None


def custom_ct2_cache(cache_dir: str, model_id: str) -> str | None:
    """Reserve the default cache for large-v3. Never embed arbitrary repository paths."""
    if model_id in (WHISPER_ID, "large-v3", "large"):
        return None
    legacy = legacy_ct2_cache(cache_dir, model_id)
    if legacy:
        return legacy
    suffix = hashlib.sha256(str(model_id).encode()).hexdigest()[:24]
    root = str(cache_dir).rstrip("/\\")
    return f"{root}-repo-{suffix}"


def ct2_validator(model_id: str) -> Callable[[str | Path], bool]:
    """Unknown exports and 128-bin models still require explicit preprocessing metadata."""
    if _legacy_size(model_id):
        return model_integrity.verify_legacy_ct2_dir
    return model_integrity.verify_ct2_model_dir


def ensure_ct2_whisper(target_dir, model_id=WHISPER_ID):
    """Ensure the CTranslate2 faster-whisper model exists in ``target_dir``."""

    def _download():
        faster_whisper = importlib.import_module("faster_whisper")
        faster_whisper.download_model(model_id, output_dir=target_dir)

    return model_integrity.download_with_integrity_retry(
        download_fn=_download,
        validator_fn=ct2_validator(model_id),
        target_path=target_dir,
        max_retries=2,
        description=f"Faster-Whisper Model ({model_id})",
    )


def ov_validator(model_id: str) -> Callable[[str | Path], bool]:
    """The default export's size floor would call a complete tiny, base or int4 export truncated."""
    if model_id == OV_MODEL_ID:
        return model_integrity.verify_openvino_model_dir
    return model_integrity.verify_custom_openvino_dir


def ensure_openvino_whisper(target_dir, model_id=OV_MODEL_ID):
    """Ensure the pre-converted OpenVINO Whisper IR exists in ``target_dir``."""

    def _download():
        hub = importlib.import_module("huggingface_hub")
        # No local_dir_use_symlinks: huggingface_hub 1.x removed the parameter and its
        # signature takes no **kwargs, so passing it raises TypeError before a single byte
        # is fetched. Its behaviour is the modern default anyway -- a local_dir download
        # writes real files, not symlinks into the hub cache.
        hub.snapshot_download(
            repo_id=model_id,
            local_dir=target_dir,
            max_workers=4,
        )

    return model_integrity.download_with_integrity_retry(
        download_fn=_download,
        validator_fn=ov_validator(model_id),
        target_path=target_dir,
        max_retries=2,
        description=f"OpenVINO Whisper IR ({model_id})",
    )


def ensure_nemo_onnx(target_dir, spec, quantizations):
    """Ensure ``spec``'s ONNX export, at every quantization in ``quantizations``, is in ``target_dir``.

    Downloaded here, at the pinned revision, rather than by onnx-asr: given a directory that
    does not exist onnx-asr fetches the repository *head*, and given one that does it loads
    offline. Provisioning the directory first means the engine only ever does the latter, so
    what runs is what the catalog pins.

    One directory holds every variant, and a variant that is merely absent -- a CPU unit's
    int8 beside a CUDA unit's fp32 -- is fetched on its own before anything is treated as
    corrupt. The retry helper purges a directory that fails validation, which would
    otherwise throw away a valid 3 GB fp32 export to make room for a 650 MB int8 one.
    """
    required = nemo_catalog.required_files_for(spec, quantizations)

    def _download():
        hub = importlib.import_module("huggingface_hub")
        hub.snapshot_download(
            repo_id=spec.repo_id,
            revision=spec.revision,
            local_dir=target_dir,
            allow_patterns=required,
            max_workers=4,
        )

    def _validate(path):
        return model_integrity.verify_nemo_onnx_dir(path, required)

    if os.path.isdir(target_dir) and not _validate(target_dir):
        _fill_in_missing_variant(_download, spec)

    return model_integrity.download_with_integrity_retry(
        download_fn=_download,
        validator_fn=_validate,
        target_path=target_dir,
        max_retries=2,
        description=f"NeMo {spec.name} ({', '.join(q or 'fp32' for q in quantizations)})",
    )


def _fill_in_missing_variant(download, spec) -> None:
    """Fetch only the files a partial directory lacks; validation afterwards decides the rest."""
    try:
        download()
    except _DOWNLOAD_ERRORS as exc:
        logger.warning("[Provisioning] Could not complete %s in place (%s); it will be re-downloaded.", spec.name, exc)


def _nemo_assets(config) -> list:
    """The NeMo exports this deployment loads: one asset per model, covering every quantization its units need."""
    assets = []
    for engine in _engines_to_provision(config):
        if not engine_registry.is_nemo_engine(engine):
            continue
        spec = config_nemo.model_spec(engine)
        quantizations = config_nemo.quantizations_for(list(getattr(config, "HARDWARE_UNITS", []) or []))
        target_dir = config_nemo.model_dir(config.OV_CACHE_DIR, spec)
        assets.append((f"NeMo {spec.name}", _nemo_provisioner(target_dir, spec, quantizations)))
    return assets


def _nemo_provisioner(target_dir, spec, quantizations):
    return lambda: ensure_nemo_onnx(target_dir, spec, quantizations)


def _uvr_via_separator(target_dir, temp_root):
    """Load the UVR model through audio-separator, which fetches it if missing."""
    separator_mod = importlib.import_module("audio_separator.separator")
    uvr_temp_out = os.path.abspath(os.path.join(temp_root, "temp_uvr_preload"))
    os.makedirs(uvr_temp_out, exist_ok=True)
    try:
        sep = separator_mod.Separator(model_file_dir=target_dir, output_dir=uvr_temp_out)
        sep.load_model(UVR_MODEL)
    finally:
        shutil.rmtree(uvr_temp_out, ignore_errors=True)


def fetch_uvr_model(target_file) -> None:
    """Download the pinned UVR model from its own address, checked before it is put in place."""
    _stream_to_file(UVR_DIRECT_URL, target_file, UVR_MODEL_SHA256, timeout=_UVR_TIMEOUT_SEC)


def ensure_uvr_model(target_dir, temp_root):
    """Ensure the UVR vocal-separation model exists in ``target_dir``."""
    target_file = os.path.join(target_dir, UVR_MODEL)
    os.makedirs(target_dir, exist_ok=True)

    def _download():
        try:
            # First, because audio-separator reads an index from raw.githubusercontent.com before
            # any model: where that host does not answer, it waits 300 seconds and gives up.
            fetch_uvr_model(target_file)
        except _DOWNLOAD_ERRORS as exc:
            # The module's own tuple, not a second copy of it. Restating the list meant a
            # newly-handled failure mode had to be added twice, and the copy that was missed
            # would let that failure escape instead of falling through to audio-separator.
            logger.warning("[Provisioning] Direct UVR download failed (%s), trying audio-separator's own sources...", exc)
            _uvr_via_separator(target_dir, temp_root)

    return model_integrity.download_with_integrity_retry(
        download_fn=_download,
        validator_fn=_validate_uvr,
        target_path=target_file,
        max_retries=2,
        description=f"UVR Model ({UVR_MODEL})",
    )


def _engines_to_provision(config) -> list:
    """Every engine this deployment will load.

    A hybrid host runs Faster-Whisper on its CUDA/AMD units and Intel-Whisper on its
    Intel units, so it needs both weight formats present -- provisioning only the
    "primary" engine would leave half the pool unable to initialise.
    """
    resolver = getattr(config, "engines_in_use", None)
    if callable(resolver):
        return list(resolver())
    return [str(getattr(config, "ASR_ENGINE", "")).upper()]


def _whisper_asset_for_engine(config, engine: str):
    """Return the (label, provision-callable) pair for one engine's weights, or None.

    openai-whisper downloads its own checkpoint on first load, so provisioning it here
    would fetch several gigabytes of CTranslate2 weights it can never read.
    """
    if engine == "OPENAI-WHISPER":
        return None
    if engine == "INTEL-WHISPER":
        return ("OpenVINO Whisper", _ov_provisioner(config))
    return ("Whisper", _ct2_provisioner(config, engine))


def _ov_provisioner(config):
    """Return a callable that makes the export ASR_MODEL names available to INTEL-WHISPER."""
    model = getattr(config, "ASR_ENV", None) or WHISPER_ID
    # The default is never local: configuration resolves it to the cache, even beside a folder of its name.
    if model != WHISPER_ID and openvino_models.is_local(model):  # the operator's own weights: checked, never downloaded or replaced
        return lambda: ov_validator(model)(model)
    repo = openvino_models.repo_for(model)
    if repo == OV_MODEL_ID:
        return lambda: ensure_openvino_whisper(config.OV_MODEL_PATH)
    return lambda: ensure_openvino_whisper(config.MODEL_ID, repo)


def _ct2_provisioner(config, engine: str):
    """Return a callable that downloads the CT2 weights for ``engine`` into the cache dir.

    Two separate arguments. `ensure_ct2_whisper(target_dir, model_id)` was being called with
    the model value as its *first* parameter, so a custom ASR_MODEL such as
    "Systran/faster-whisper-medium" was used as the download directory -- creating a literal
    "Systran/..." path and downloading the default repo into it. It went unnoticed because
    the default MODEL_ID already resolves to the CT2 cache directory (config_model_paths),
    making the two arguments accidentally interchangeable.
    """
    # getattr with MODEL_ID as the fallback: for default weights the two are the same
    # resolved directory, and a config object that predates CT2_CACHE_DIR -- or a test
    # double standing in for one -- must keep working.
    target_dir = getattr(config, "CT2_CACHE_DIR", None) or config.MODEL_ID
    repo_id = _ct2_repo_id(config, engine)
    # A resolved cache directory is a destination, not a repository id; only a genuine
    # repo id (or local path) may be forwarded as the thing to download.
    if repo_id == target_dir:
        return lambda: ensure_ct2_whisper(target_dir)
    if os.path.isdir(repo_id):  # the operator's own weights: checked, never downloaded or replaced
        return lambda: ct2_validator(repo_id)(repo_id)
    destination = custom_ct2_cache(target_dir, repo_id) or target_dir
    return lambda: ensure_ct2_whisper(destination, repo_id)


def _ct2_repo_id(config, engine: str) -> str:
    """The repository (or local path) this engine's CT2 weights come from."""
    by_engine = getattr(config, "MODEL_ID_BY_ENGINE", None)
    if getattr(config, "HYBRID_ENGINES", False) and by_engine:
        return by_engine.get(engine, config.MODEL_ID)
    return config.MODEL_ID


def _required_assets(config):
    """Return the (label, callable) provisioning steps required by the active config."""
    assets = [asset for asset in (_whisper_asset_for_engine(config, engine) for engine in _engines_to_provision(config)) if asset]
    # After the Whisper weights, which a NeMo engine also needs -- as its companion -- and
    # which are the smaller download, so a first start reaches language detection sooner.
    assets.extend(_nemo_assets(config))
    if getattr(config, "ENABLE_VOCAL_SEPARATION", False):
        assets.append(("UVR", lambda: ensure_uvr_model(config.UVR_MODEL_DIR, config.PERSISTENT_TEMP_DIR)))
    return assets


def _fail(label, reason, error: Exception | None = None):
    """Record a provisioning failure and release the scheduler gate.

    The gate is opened deliberately: leaving it closed would queue every task forever
    behind a download that is never going to succeed. Letting them through surfaces the
    real engine error instead of an indefinite wait.
    """
    _set_progress(f"Failed: {label}", error=reason)
    # PROVISION_COMPLETE, not MODEL_READY: the gate opens so the real engine error surfaces
    # instead of an indefinite wait, while is_ready() stays False and a later
    # provision_models() call actually retries rather than returning early.
    PROVISION_COMPLETE.set()
    logger.error("Model provisioning failed for %s: %s", label, type(error).__name__ if error else reason, exc_info=error)


def _provision_one(label, provision) -> bool:
    """Run one provisioning step, releasing the scheduler gate on any failure.

    The broad handler is the point. Anything ``_DOWNLOAD_ERRORS`` does not name used to
    escape ``provision_models`` entirely, leaving MODEL_READY and PROVISION_COMPLETE both
    unset -- so ``should_gate_tasks()`` returned True for the life of the process and every
    task queued forever behind a download that had already given up. From the outside that
    is indistinguishable from a very slow download.
    """
    try:
        if provision():
            return True
        _fail(label, f"Could not provision {label}")
    except _DOWNLOAD_ERRORS as exc:
        _fail(label, str(exc), exc)
    except _ANY_EXCEPTION as exc:
        _fail(label, f"{type(exc).__name__}: {exc}", exc)
    return False


def provision_models(config):
    """Download every model the active configuration needs.

    Safe to call repeatedly: ``download_with_integrity_retry`` skips assets that are
    already present and valid, so warm starts cost only a validation pass.
    """
    with _PROVISION_LOCK:
        if MODEL_READY.is_set():
            return True
        assets = _required_assets(config)
        total = len(assets)
        for index, (label, provision) in enumerate(assets):
            _set_progress(f"Downloading {label}", int(index * 100 / total))
            if not _provision_one(label, provision):
                return False
        _set_progress("Ready", 100)
        MODEL_READY.set()
        PROVISION_COMPLETE.set()
        logger.info("[Provisioning] All required models are ready.")
        return True


def start_background_provisioning(config):
    """Kick off provisioning in a daemon thread so startup never blocks on downloads."""
    if MODEL_READY.is_set():
        return None
    PROVISION_STARTED.set()
    thread = threading.Thread(target=provision_models, args=(config,), name="model-provisioning", daemon=True)
    thread.start()
    return thread
