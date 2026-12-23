# Storage and Persistence Hygiene Skill

Use this skill when touching temp files, upload handling, history retention, or cleanup flows.

## Objective

Guarantee cleanup correctness and persistent-state integrity.

## Checklist

1. All transient files are registered and deleted in `finally` blocks. Middleware cleanup is shielded from cancellation, then always resets the request registry and writes the completion log. The regression holds the cleanup worker until an AnyIO cancel scope fires, then checks the file removal, registry reset, and completion log. For async routes that use AnyIO worker threads, initialize one request-scoped registry before dispatch so worker-created assets and route cleanup share ownership.
2. Error paths clean partial outputs and descriptors.
   A failed upload may rewind and retry once. Propagate terminal I/O errors to the server error handler and keep empty input a client error. On cancellation, defer removal until the outstanding open or close completes. Never retry a cancelled upload. Run the upload, close and route regressions in the Docker test image.
3. Persistent artifacts are limited to intended locations (`model_cache`, state/history/logs).
4. Temp-directory fallback has two layers. **Startup** (`config_paths._temp_dir()`): if `WHISPER_TEMP_DIR` cannot be created or is not writable, select a dedicated whisper-owned directory under `{tempfile.gettempdir()}/whisper-runtime/temp` — never bare system temp, because `TEMP_DIR` is published into `get_approved_roots()` for caller `local_path`/`video_file`. **Runtime** (`resolve_temp_dir` / `get_temp_dir`): checks **writability first**, then the free-space threshold for tmpfs vs persistent storage, and may select `PERSISTENT_TEMP_DIR`. If that persistent directory is also unwritable, the runtime uses `{tempfile.gettempdir()}/whisper-runtime/temp` rather than handing callers a path that raises `PermissionError`. Startup sweeps that owned fallback directory together with `TEMP_DIR` and `PERSISTENT_TEMP_DIR`. Shared roots `/tmp`, `/var/tmp`, `/dev/shm`, and `tempfile.gettempdir()` are never swept. Sweeping is limited to directories that carry the `.whisper-owned` marker. Startup writes that marker only for a dedicated leaf that is new, empty, or already marked. A pre-existing non-empty shared directory is left unmarked and unswept. If listing that directory raises `OSError`, startup leaves it unmarked and continues. An unwritable configured tmpfs (Portainer/custom compose that sets `WHISPER_TEMP_DIR=/tmp/whisper` but omits `tmpfs: /tmp/whisper:size=2G,mode=1777`) must not collapse uploads into the misleading `No audio source provided`. When **neither** runtime candidate meets the free-space threshold, `resolve_temp_dir` logs a warning and returns the persistent directory anyway -- it does not raise. That is deliberate: the function only *selects* a path and runs while resolving config on the request path, so raising turned a capacity warning into a hard failure for every request. Callers that need space to be guaranteed must check it themselves. Media volume mounts remain optional; the upload path must work without them (`tests/integration/test_bazarr_upload_without_mounts_e2e.py`).
5. Cleanup routines do not remove active-session artifacts. Age does not show that a file is unused: a paused task's separated vocals can be hours old. Hold any cached file a task opens again after a pause with `file_lease.scope()`, take the lease before the next `check_preemption()`, and delete cached files only through `file_lease.remove_if_unused()`. The lease is a `flock`, so it also holds against the isolated worker processes.
   `cleanup_old_logs` removes only `whisper_pro.log.<date>` files directly in `LOG_DIR`, which is also the state directory. Never widen it to other names or subdirectories.
6. Task history, statistics and telemetry are never lost (hard rule in `AGENTS.md`). A file that cannot be parsed is moved to `<name>.damaged-<time>`, an unreadable one is never saved over, and saves are flushed before the swap (`modules/monitoring/io_utils.py`, `tests/monitoring/test_user_data_survives.py`).
7. Upgrade compatibility is preserved: legacy history/analytics paths are imported into current state storage when present.

## Validation Commands

```bash
docker run --rm -v "${PWD}:/app" whisper-pro-asr-test python3 -m pytest --no-cov tests/unit/test_routes_utils_upload.py tests/unit/test_upload_close.py tests/integration/test_routes.py tests/test_utils_hygiene.py tests/monitoring/test_history_manager.py tests/integration/test_system_routes.py -q
```

## Done Criteria

- No storage leaks in happy/error paths.
- History and telemetry persistence remain stable.
