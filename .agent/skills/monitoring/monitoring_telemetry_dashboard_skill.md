# Monitoring, Telemetry, and Dashboard Skill

Use this skill for any changes that impact task visibility, ordering, progress, or analytics.

## Objective

For CPU-only OpenVINO discovery on explicit Intel UVR requests, verify one
`engine.device_unavailable` warning per requested family per process with
`reason=uvr_cpu_only` and a `cause`: `device_not_mapped` (no device node),
`device_not_permitted` (render group) or `driver_rejected` (host driver). `chip` carries the PCI model ids, or `not_readable` when there is no device node or readable id. This indicates a discovery fallback. Only a genuine
provider failure can trip the runtime circuit breaker. Check device mappings,
render group access and drivers when investigating the warning.

Keep stderr classification independent from local writes. Simulate a blocked sink across
worker restarts and verify that each socket closes. Scrub filenames, absolute paths and package
paths in structured error frames as well as messages. Verify the serialized SDK payload.
Construct real worker channels for cancellation tests and mock only their connections.
Check both terminal acknowledgements and retained diagnostics on intermediate events.

Keep observability trustworthy across:

- `/status` payload (task list, ordering, status values)
- Dashboard active/queued/history rendering
- Telemetry retention/downsampling
- Analytics aggregation
- Frontend status rendering (icons, badges, hints)

## Non-Negotiable Display Rule

No placeholder of any kind is allowed ever in dashboard-visible status/stage output.
Forbidden display values include (non-exhaustive): `unknown`, `none`, `null`, `undefined`, `(0/0)`, `resuming`, and sentinel placeholder labels.
If runtime state is undefined, normalize it to a concrete canonical runtime label before payload assembly and frontend rendering.

## Key Invariants & Display Rules

### 1. Task Ordering Determinism

Dashboard task list MUST always render in this **exact** order:

1. **Active Tasks First** (all `status='active'`)
   - Sort by `start_time` ascending (oldest first)
   - Tie-break by `task_id` lexicographic order
   - No priority override inside active tier (pure time order)

2. **Then all Non-Active Tasks** (`queued`, `initializing`, `post-processing`, `completed`, `failed`)
   - Sort by `start_time` ascending
   - Tie-break by `task_id` lexicographic order

**Verification**: Calling `/status` multiple times on a stable (no new arrivals) system MUST return tasks in identical order.

### 2. Status + Stage Display Combinations

| Status | Stage | UI Display | Icon | Color | Pulse |
| -------- | ------- | ------------ | ------ | ------- | ------- |
| `initializing` | (any) | "Initializing" | ⏳ hourglass_top | Gray | ✗ |
| `queued` | contains "Paused for Priority Task" | "Paused for priority task" | ⏳ hourglass_empty | Orange | ✗ |
| `queued` | (other or null) | "Waiting for hardware" | ⏳ hourglass_empty | Orange | ✗ |
| `active` | (any) | <stage_name> | ♻️ sync | Blue | ✓ |
| `post-processing` | (any) | "Finalizing..." | ♻️ sync | Blue | ✓ |
| `completed` | (any) | (hidden; history only) | ✅ check | Green | ✗ |
| `failed` | (any) | (hidden; history only) | ❌ error | Red | ✗ |

### 3. Priority Task Visibility & Preemption

- Priority tasks (`/detect-language` and `/detectlang`, language identification) are registered with `status='queued'` (never `initializing`).
- Priority tasks appear immediately in `/status` upon registration.
- When priority task preemption triggers, concurrent standard tasks transition to `queued` with stage "Paused for Priority Task".
- Upon priority completion, standard tasks resume: briefly may appear `queued`, then immediately transition back to `active`.
- **Expected behavior**: No stuck queued tasks after priority preemption completes.

### Endpoint Surface Taxonomy

- `/asr` and `/v1/audio/...` are equivalent standard-priority ASR surfaces.
- `/detect-language` and `/detectlang` are equivalent high-priority language-ID surfaces.
- Monitoring and analytics may display these surfaces separately for observability, but scheduler class semantics must remain equivalent within each class.

### 4. Hardware Utilization Telemetry

- Active tasks with stage containing "inference"/"transcrib" count toward ASR utilization.
- Active tasks with stage containing "isolation"/"uvr"/"separation" count toward UVR utilization.
- Tasks in other stages (for example initialization, standardization, file I/O, or post-processing without active accelerator work) must not light up Intel GPU/NPU or CUDA fallback utilization.
- Utilization % calculated as: `(actual_active_count) / hardware_unit_count * 100`.
- Queued tasks do NOT count toward utilization (they are not consuming hardware).
- CUDA utilization is sourced from `nvidia-smi`.
- AMD utilization counts UVR/preprocessor accelerator work only (ROCm/MIGraphX/DirectML). AMD ASR runs on CPU and must not light the AMD GPU chart.
- AMD sysfs probes must map AMD-vendor DRM cards by unit index and must not glob every `card*` node.
- Dashboard polls `/status` and `/history` with `X-API-Key` from localStorage (`whisper_api_key`); administrative POSTs use `whisper_admin_api_key` with API-key fallback.
- Intel GPU and NPU utilization should prefer native Linux device counters, scan all matching paths for the active unit, preserve zero as a valid native reading, and then fall back to Windows performance counters and finally task/activity inference.
- CUDA utilization should prefer `nvidia-smi`, and only then use synthetic task/activity fallback when direct polling is unavailable.
- Dashboard rendering must continue to read `telemetry.hardware_util` keyed by unit id, with legacy singleton fields treated as compatibility-only fallback paths.
- Telemetry history snapshots should preserve `hardware_util` so the hardware chart can replay per-unit GPU/NPU/CUDA usage instead of flattening history to legacy aggregate fields.
- History cards should display the hardware unit used for execution. If runtime `unit_id` is cleared during post-processing, the dashboard must fall back to persisted history hardware fields (for example `history_unit_id`).
- History hardware tag markup (`_historyHardwareTagMarkup`) must HTML-escape labels before `innerHTML` interpolation so unknown/family labels derived from `unitId` cannot inject markup. Callers (`getHwIconAndLabel` live path and meta fallback) pass raw labels into the helper.

### 5. Live Progress Updates

- Dashboard polls `/status` every 2 seconds.
- Task progress fields (`current_position`, `progress`, `stage`) update in-place without removing/re-adding task card.
- Log buffers auto-scroll to bottom on update.
- Chart downsampling: server limits to 300 points; client applies additional downsampling for browser performance.
- Server-side telemetry downsampling occurs while holding the telemetry lock, so dashboard responses copy at most 300 history points rather than a full retention deque.
- Hardware-engine badge placeholders (`unknown`, `none`, `null`, `undefined`, `resuming`, and equivalent empty values) normalize to `ready` before display.
- Hardware acceleration chart labeling/style contract: each non-CPU series custom legend badge must include `type + unit id` (for example `CUDA CUDA:0 - NVIDIA GPU 0`) and use deterministic per-type differentiation so overlapping lines remain readable (CUDA solid/circle, Intel GPU dashed/square, NPU short-dashed/triangle). Marker cadence on the chart line must also vary per unit so symbols appear at different intervals across series.
- Multi-unit fallback contract: if `telemetry.hardware_util` is absent, dashboard rendering must still resolve per-unit values (not singleton type values) for repeated unit types by using unit-ID keyed and index-based legacy fields for CUDA, Intel GPU, and NPU units.

## Status Payload Contract

### `/status` Response Fields (per task object)

```json
{
  "task_id": "uuid-string",
  "type": "Transcription|Language Detection|Vocal Separation",
   "status": "initializing|queued|active|post-processing|completed|failed",
  "stage": "Pipeline stage name (e.g., 'Inference', 'Paused for Priority Task')",
  "start_time": 1234567890 (Unix timestamp),
  "progress": 0-100 (integer percent),
  "current_position": "HH:MM:SS or media timestamp",
  "is_priority": true|false
}
```

**Validation**:

- Dashboard-visible status values must be concrete and non-placeholder.
- Stage field MUST contain "Paused for Priority Task" during preemption (not optional).
- `start_time` MUST be populated for deterministic ordering.
- No extra fields that leak internal state.
- No placeholder-like status/stage values in dashboard-visible payload fields.

## Validation Commands

```bash
# Run full monitoring + concurrency test suite
.venv/bin/python -m pytest tests/monitoring/ tests/inference/scheduler/test_scheduler.py tests/inference/scheduler/priority/ -v -k "status or order or preemption"

# Run telemetry-specific tests
.venv/bin/python -m pytest tests/monitoring/test_telemetry_loop.py tests/monitoring/test_history_manager.py -q

# Manual endpoint validation
curl -s http://localhost:9000/status | jq '.tasks[] | {task_id, status, stage, start_time, is_priority}'

# Verify:
# - All statuses are one of 7 canonical values
# - Task ordering matches deterministic rules (active first, then time-ordered)
# - No duplicate task_ids
# - Queued tasks show stage with 'Paused' info if preempted
# - No 'unknown' status unless bug indicator
```

## Frontend Rendering Alignment

### Better Stack crash reporting, logs and analytics

Keep repository IDs readable, scrub dot-relative paths, and omit rejected paths from warnings. Verify that SDK failures still allow Logs delivery.

- `modules/monitoring/error_reporting.py` is on by default (project Better Stack `DEFAULT_DSN`) with an opt-out: `SENTRY_ENABLED=false` (locks it) or the dashboard Settings switch (`crash_reporting_enabled` in `POST /system/settings`, persisted to `STATE_DIR/sentry_preference.json`; a saved file that cannot be read counts as an opt-out). The Sentry SDK is kept; only the DSN points at Better Stack. `Dockerfile.test` and `tests/conftest_bootstrap.py` set `SENTRY_ENABLED=false`; any test that starts the app with reporting unlocked must install a fake `sentry_sdk` first so nothing reaches the real project. `task.completed` is emitted only from `modules/monitoring/task_analytics.report_finished()` in the scheduler archive step (one per task, ASR and LD); do not add emits on individual success paths, or tasks are double-counted. Event properties must stay coarse and non-personal (no file names, text, request data). New analytics events MUST be added to `EVENTS` and `docs/OBSERVABILITY.md` -- `capture_event()` raises on unknown names.
- Never put audio, transcripts, file names or keys in event properties; `before_send`/`before_breadcrumb` redact paths (including paths with spaces up to their extension), bare media/subtitle file names, IP addresses (before paths, so a route cannot swallow a client address) and `key=value` secrets (breadcrumbs, exception values, log messages, extra fields, every event tag, and the query is cut from `request.url`), replace `extra.task_ctx` with `[task]`, and drop `[Security Audit]` breadcrumbs, but don't rely on it. Hugging Face repo ids are not treated as paths. With reporting enabled, route `app.started`, `task.completed` and `task.preempted` only to configured Logs. Keep `engine.device_unavailable` as a warning in Errors alongside failures such as `task.failed`. Test with and without a Logs sink. Exclude the structured analytics logger from SDK capture to avoid duplicate issues and breadcrumbs. Client 4xx failures log at WARNING and do not emit `task.failed`. INFO+ log lines become breadcrumbs, so log paths and file names at DEBUG only. The SDK Logs channel stays off (`LoggingIntegration(level=None, ...)`); `uvicorn.access` is ignored for both Logs and events.
- `sdk.init()` keywords must be valid for the pinned sentry-sdk 3.x (`data_collection`, `profile_session_sample_rate`; `send_default_pii`/`profiles_sample_rate` are rejected). `test_init_options_are_accepted_by_the_real_sdk` checks them against the real SDK; an init failure is logged and never stops startup.
- `/system/client-error` forwards only an allowlisted `kind` (`error`/`unhandledrejection`) and a `page` mapped to `dashboard`/`analytics` (`/system/analytics` included; anything else becomes `other`); the message is never sent, and an empty body is dropped. It streams at most 4 KB and accepts 30 reports/minute server-side.
- `modules/core/betterstack_logs.py` attaches `logtail.LogtailHandler` from `setup_logging()` without replacing console, file or dashboard handlers. `LOGTAIL_ENABLED=false` opts out. Tests and `Dockerfile.test` set that flag. Analytics events from `capture_event()` are also written as structured log lines. Redact a handler-local copy with `error_reporting.redact()` before a record leaves the process, replace non-empty `task_ctx` with `[task]`, scrub every extra LogRecord field Logtail serializes, including names that start with `_`, scrub secret-named extras to `[scrubbed]` after normalizing hyphens to underscores so `api-key` and `x-api-key` match `api_key`, scrub exception text, leave the original record for local handlers, and drop `[Security Audit]` lines and `uvicorn.access` records.
- Dashboard JS errors go through `dashboard/core/error_reporter.js` -> `POST /system/client-error`; keep it first in both JS manifests.

### Visual system: Material 3 Expressive

- Styling is layered by `template_loader.load_page_html_and_css()`: `responsive_shared.css` -> page CSS -> `m3_expressive.css` (last, authoritative). Pinned by `tests/monitoring/test_template_loader_m3e.py`.
- Put new colors, radii and motion in `m3_expressive.css` as `--md-sys-*` tokens, and typefaces as `--md-ref-typeface-*`; legacy variables (`--card-bg`, `--item-bg`, ...) are aliases onto M3 surface-container roles -- never hard-code hex values in page CSS or JS.
- Spatial changes (radius, transform, width) use the spatial spring tokens; color/opacity use the effects spring (no overshoot). Keep the `prefers-reduced-motion` block intact.
- `.material-icons-sharp` is rendered with Material Symbols Rounded; keep the class name (JS creates it).

The frontend dashboard feature scripts (`dashboard/features/runtime.js` and `dashboard/features/speed_status.js`) MUST implement status rendering per these rules:

1. **Badge Colors & Icons**:
   - active → badge-active, sync icon with pulse
   - queued → badge-queued, hourglass icon
   - initializing → badge-initializing, hourglass_top icon
   - completed → badge-completed (history only), check icon
   - failed → badge-failed (history only), error icon
   - unknown is internal-only and must never be rendered in dashboard-visible task cards

2. **Hint Text for Queued Tasks**:

   ```javascript
   const isPausedForPriority = t.status === 'queued' && 
     (t.stage || '').toLowerCase().includes('paused for priority task');
   const hint = isPausedForPriority 
     ? 'Paused for priority task' 
     : 'Waiting for hardware';
   ```

3. **Task Ordering in Rendered List**:
   - Must match backend ordering rules (active first, then one non-active tier)
   - Non-active tasks sort by `start_time` ascending, tie-break by `task_id` lexicographic order
   - Sort function must be deterministic and repeated calls produce same order

## Change Impact & Validation

Any code change touching the following MUST be validated against these rules:

- Scheduler status update or transition logic
- Preemption triggering or resumption
- Dashboard status rendering
- Status payload assembly in `/status` endpoint

### Mandatory Checks After Changes

1. **Order consistency test**: Call `/status` 5 times in quick succession; assert identical ordering all 5 times.
2. **Status rendering test**: For all 7 statuses, verify badge class, icon, and pulse animation match table above.
3. **Preemption test**: Verify queued tasks show "Paused for Priority Task" stage during priority preemption.
4. **Utilization telemetry test**: Verify active task counts correctly toward hardware utilization %.

## Done Criteria

- Dashboard ordering and stage transitions are correct per rules above.
- Task list deterministically orders active-first, then time-ordered within each status tier.
- Queued tasks correctly display "Paused for priority" vs "Waiting for hardware" hints based on stage.
- Telemetry and history tests pass: all 7 status values appear correctly in aggregations.
- No broken status payload fields.
- Frontend tests pass with ≥90% lines/statements coverage (branches/functions pragmatic).

## Exception triage

Preserve exception objects via `exc_info` for HTTP 500 and engine initialization errors.
Correlate Better Stack reports with task outcomes. Test isolated CUDA aborts before and after the first segment.
Keep the retry bounded to one fresh worker. Verify the complete delivered prefix before emitting new output.
Reject changed or truncated prefixes and check that cancelling a retry releases the channel.
For silent fallbacks, use `handled.record` with an allowlisted stage documented in `docs/OBSERVABILITY.md`.
Keep diagnostic class names ASCII-only. Test replay failures on iteration separately from stream setup.
Keep raw stderr and exception text out of these reports. Check opt-out, duplicate suppression, SDK envelopes
and spawned worker recovery in `tests/monitoring/test_handled.py` and `test_error_reporting.py`.

## Completion analytics verification

Exercise the installed Logtail SDK in a subprocess with an offline HTTP 500 uploader.
Keep the worker daemonized and the flush timeout at two seconds. A timeout alone
cannot bound interpreter exit when Python joins a non-daemon worker first.

Keep finite timing fields numeric through Logtail serialization. Check optional isolation and montage durations, end-to-end versus inference real-time factor, and configured versus actual hardware. Never substitute zero for an unavailable optional stage. Verify opt-out, redaction and one SDK event per error-level catalog call with both destinations enabled.
