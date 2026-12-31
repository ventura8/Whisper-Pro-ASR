# Observability: Better Stack Crash Reporting, Logs and Analytics Events

Whisper Pro ASR sends failures and catalogued warnings to [Better Stack Errors](https://betterstack.com/docs/errors/start/).
Routine analytics require a configured Logs source. The Errors DSN alone cannot deliver them.
Application logs and the full analytics catalog can be sent to [Better Stack Logs](https://betterstack.com/docs/logs/python/) through `logtail-python` when a source token is set.
Since v1.6.1 reporting is **on by default** and uses the project's own DSN
(the DSN ships in the image as `error_reporting.DEFAULT_DSN`; a DSN only allows sending events, never reading them).
Operators opt out in either of two ways:

- **Environment**: `SENTRY_ENABLED=false` (also `0`, `no`, `off`). This also locks the dashboard switch off.
- **Dashboard**: Settings → *Crash reporting & usage analytics* switch → *Save Configuration*. The choice takes effect
  immediately and is saved in `STATE_DIR/sentry_preference.json`, so it survives restarts. A saved file that cannot be read counts as an opt-out. Changing it needs the admin key
  like every other setting (`POST /system/settings` with `{"crash_reporting_enabled": false}`).

The test image (`Dockerfile.test`) and the test suite set `SENTRY_ENABLED=false` and `LOGTAIL_ENABLED=false`, so tests and CI never report.
The code is in `modules/monitoring/error_reporting.py`, and the `sentry-sdk` package is imported only when needed.
The environment variable names stay `SENTRY_*` because the SDK and Compose already use them.

## Configuration

| Variable | Default | Meaning |
| --- | --- | --- |
| `SENTRY_ENABLED` | `true` | `false` turns reporting off and locks the dashboard switch. |
| `SENTRY_DSN` | *(project DSN)* | Send to a different DSN instead. Empty means the project Better Stack DSN. |
| `SENTRY_ENVIRONMENT` | `production` | Environment tag. |
| `SENTRY_TRACES_SAMPLE_RATE` | `0.0` | Performance-tracing sample rate, clamped to 0-1. |
| `SENTRY_PROFILES_SAMPLE_RATE` | `0.0` | Profile session sample rate (`profile_session_sample_rate` in sentry-sdk 3.x), clamped to 0-1. |
| `LOGTAIL_ENABLED` | `true` | `false` turns Better Stack Logs off. |
| `LOGTAIL_SOURCE_TOKEN` | *(unset)* | Better Stack Logs source token. Log shipping stays off until this is set. |
| `LOGTAIL_INGESTING_HOST` | `s3000337.eu-central-1a.betterstackdata.com` | Better Stack Logs ingesting host. |

Each SDK event is tagged with the release `whisper-pro-asr@<VERSION>`. At startup, global tags `engine`, `device`, `build_target` (same source as `server_name`), `cpu_count`, `hardware_units` (accelerator names), `unit_types` and `unit_count` are set once startup has finished, so a crash after that shows which accelerator path it happened on (a crash during startup itself carries only the release). They are written to the SDK global scope and replayed there when reporting is re-enabled from the dashboard, so they stay on later events. Stack traces are attached to `logger.error` messages too. An explicit `LoggingIntegration(level=None, breadcrumb_level=INFO, event_level=ERROR)` keeps the last 100 INFO+ log lines as breadcrumbs and sends ERROR+ records as events. `level=None` keeps the SDK Logs channel off, because it has no redaction hook. `uvicorn.access` is excluded from both.

## What is captured

From v1.6.4, HTTP 500 and engine initialization logs carry the caught exception and traceback.
For isolated model loads, the parent also attaches up to eight worker module, function and
line locations. No worker source text, local variables or absolute paths are sent in these
locations. The reporting hook removes file and package paths from structured stack frames.
A `WorkerAborted` event can precede a successful task when isolated Faster-Whisper retries a CUDA abort.
Correlate the timestamp and release with `task.failed` and the HTTP error ID before counting failures.
On POSIX, the isolated Faster-Whisper worker also forwards stderr locally. When the worker dies during a receive,
the parent can attach a recognized CUDA, cuBLAS or cuDNN failure category to the exception.
The observer never uploads raw stderr. Its shared local writer buffers at most 32 blocks.
Output can be lost under backpressure or if the observer cannot start. A blocked local writer
does not hold the worker's diagnostic socket. Handled fallback metadata is collected even
when the parent is draining a cancelled stream, then reported outside the channel lock.
Use local container logs for full native diagnostics.

### Handled failures

Filter Better Stack Errors by `fallback_stage` and warning level to find recoverable failures.
Each event carries the exception class and a `catch_line` tag (zero if there is no traceback).
The recovery stages `engine.worker_retry`, `engine.cpu_retry`, `uvr.worker_retry` and `uvr.device_retry` also say
what failed: `failed_command` and `silent_sec` for a worker that hung, `failed_command` with `killed_by_signal`
(9 is usually the kernel, for memory) or `exit_code` for one that died, and `failure` for one that reported an
error: a known driver or memory phrase, or `other`.
Events omit the exception message, request, breadcrumbs and local variables. They follow the Errors opt-out.
The application limits these reports to one per stage and exception class per five minutes per process,
with 128 recent combinations retained. A warning can accompany a successful request.

| Area | Stages |
| --- | --- |
| Vocal separation | `uvr.load`, `uvr.onnx_setup`, `uvr.disk_full`, `uvr.cpu_retry`, `uvr.original_audio`, `uvr.worker_retry`, `uvr.device_retry` |
| Speech processing | `vad.analysis`, `gap.language`, `gap.scan`, `gap.extract`, `gap.decode`, `diarization.fallback` |
| Engine recovery | `engine.worker_retry` (a fresh worker), `engine.cpu_retry` (an Intel or NVIDIA engine moved to the CPU) |
| Lifecycle | `engine.unload`, `uvr.unload`, `engine.shutdown`, `uvr.shutdown` |
| Uploads and persistence | `upload.async_write`, `upload.sync_write`, `storage.cleanup`, `storage.read`, `storage.history_import`, `storage.analytics_read` |

### Other reports

- **Crashes**: unhandled FastAPI exceptions and `logger.error(...)` records, through the SDK's FastAPI integration and the logging integration configured above. If `sdk.init()` itself fails, an error is logged and the service starts without reporting.
- **Analytics events**: Starting with v1.6.4, `app.started`, `task.completed` and `task.preempted` go only to configured Logs. Without a Logs token these events stay out of both remote destinations. Older releases can still send informational messages to Errors. A group count includes repeated occurrences.
- **Actionable events**: Errors receives `engine.device_unavailable` at warning level and `task.failed`, `engine.init_failed` and `dashboard.js_error` at error level. Each carries an `event` tag and redacted properties. The SDK excludes the structured analytics logger from event capture so the Logs copy cannot trigger a second report. Client 4xx responses do not produce `task.failed`.
- **Application logs**: `modules/core/betterstack_logs.py` attaches a `LogtailHandler` beside the existing console, file and dashboard handlers. INFO+ lines are redacted with the same path, file-name, IP and secret rules as crash reporting. `task_ctx` filenames become `[task]`, every extra LogRecord field Logtail serializes (including names that start with `_`) and exception text are scrubbed on a handler-local copy so local logs keep the original text, secret-named extras become `[scrubbed]` after hyphen and underscore names are treated as the same key (`api-key`, `x-api-key`, `api_key`), and `[Security Audit]` lines plus `uvicorn.access` records stay local.
- **Dashboard errors**: uncaught JS errors and unhandled promise rejections. `dashboard/core/error_reporter.js` sends them to `POST /system/client-error`, which reads at most 4 KB of body (bounded while streaming, not after buffering), rejects malformed or over-deep JSON, and forwards at most 30 reports per minute process-wide. The browser never sees the DSN, and reports are limited to 10 per page load.

### Damaged history files

`task_history.json`, `analytics_stats.json` and `telemetry_history.json` are never replaced because they could not be read. Tasks that finish while the statistics cannot be read are counted once they can. A damaged one is kept beside the new one as `<name>.damaged-<time>`, and `storage.read` or `storage.analytics_read` is reported. The task history holds the newest 1,000 tasks. The statistics have no limit.

### Grouping

A report without an exception carries a fingerprint: its text and the tags `event`, `fallback_stage`, `context`, `error`, `reason`, `cause` and `family`, with numbers and ids replaced by `#`. So `task.failed` is one issue per cause, and one cause is one issue whatever file or timestamp it hit. Exceptions keep Better Stack's grouping by type and call stack.

### Repeated failures

The same failure is sent at most five times an hour per process (`report_throttle`). The first
report of the next hour has a `repeats_held_back` tag with the number that were not sent, so
occurrence counts from v1.6.5 on are lower bounds. The local log keeps every occurrence.

### Logs shutdown

The optional Logs handler uses a daemon worker with the SDK's queue and retries.
At normal interpreter shutdown, logging gives the handler two seconds to flush.
If the endpoint is unavailable, remaining records can be lost. Retry sleeps do
not keep the process alive. Errors use their own SDK and transport.

## Event catalog

Structured analytics logs include `release`, `configured_engine` and `configured_device` when available. Per-event properties take precedence. Use task hardware fields to identify execution. Coalesced detections can reuse the same underlying stage timings. Missing optional stages are omitted, and timings can overlap.

The single source is `error_reporting.EVENTS`. `capture_event()` rejects any name that is not in it, so this list stays complete.

| Event | Level | Properties | Emitted from |
| --- | --- | --- | --- |
| `app.started` | info | `version`, `engine`, `device` | `whisper_pro_asr.lifespan` |
| `task.completed` | info | `task_type`, `endpoint` (`asr` / `openai_transcriptions` / `openai_translations` / `detect_language` / `other`), `priority`, `unit_type`, `unit_name`, `language`, `language_probability`, `segments` (count), `audio_sec`, `total_sec` (0 when the task has no valid start time), `queue_sec`, `inference_sec`, `real_time_factor` (inference seconds per audio second), optional `end_to_end_real_time_factor` (elapsed seconds per audio second when both are positive), `isolation_sec` and `montage_sec` when recorded | `task_analytics.report_finished`, called once per task when the scheduler archives it (ASR and language detection, coalesced or not) |
| `task.preempted` | info | `unit_type` | `task_analytics.report_preempted`, when a running task pauses for a priority language-detection task |
| `task.failed` | error | `status_code`, `context`, `reason` (redacted, 200 characters) | `scheduler.task_helpers.record_task_failure` |
| `engine.init_failed` | error | `engine`, `unit`, `error` (exception class) | `runtime.init_failures.record_init_failure` |
| `engine.device_unavailable` | warning | `family`; for CPU-only discovery also `reason=uvr_cpu_only` and `cause` (`device_not_mapped` / `device_not_permitted` / `driver_rejected`) and `chip` (PCI model ids, or `not_readable`) | `openvino_resolver.mark_openvino_family_unavailable`, `preprocessing.provider` |
| `dashboard.js_error` | error | `kind` (`error` / `unhandledrejection`), `page` (`dashboard` / `analytics`, mapped from the path); any other value is sent as `other`, and the message is never sent | `POST /system/client-error` |

To add an event, add it to `EVENTS`, add a row to this table, and add a test.

## Privacy

- `server_name` is the build target (`BUILD_TARGET`, else the `WHISPER_IMAGE_EDITION` every published image sets), never the host name, which can identify a person's machine when the container uses host networking. `in_app_include` marks this service's frames so issues group on our code, not on library frames.

- `data_collection` turns off user info, HTTP bodies and stack-frame local variables (sentry-sdk 3.x replaced `send_default_pii` with this). The `before_send` hook removes request bodies, cookies, query strings and user/IP data. Request headers are cut down to `Accept`, `Content-Type` and `Content-Length`, so client IPs in `X-Forwarded-For` / `X-Real-IP`, auth headers and the user agent never leave the process. It also replaces any extra key containing `token`, `api_key`, `authorization`, `cookie` or `dsn` with `[scrubbed]`, after treating hyphens and underscores as the same name so `api-key` matches `api_key`.
- `before_send` and `before_breadcrumb` also redact absolute paths (`[path]`, including ones with spaces up to the file extension), bare media/subtitle file names (`[file]`, including names with spaces), IP addresses (`[ip]`, IPv4 and full or compressed IPv6, redacted before paths so a route cannot swallow a client address) and `key=value` secrets from breadcrumb messages, exception values, log messages and extra fields. Hugging Face repo ids such as `Systran/faster-whisper-large-v3` are left readable. `extra.task_ctx` is replaced with `[task]` because it carries the request file name. Every tag value goes through the same `redact()`, and `[Security Audit]` lines (client IP, user agent) never become breadcrumbs. Source paths and upload file names are logged at DEBUG only, which never reaches Better Stack. Request-start logs keep only allowlisted query keys and a simple `type/subtype` Content-Type, including for a request later rejected by API-key checks.
- The request URL keeps its path only: the host is replaced with `[host]`, because it is this server's own address.
- Every report carries a random installation id (a UUID v4), so failures can be counted per installation and a fix can be checked against the installations it was for. It is derived from nothing on the machine. It is saved as `installation_id` in the state directory when reporting first starts, never created or sent while reporting is off, and replaced by a new one if you delete the file. In Better Stack it is the anonymous user id, so "affected users" means affected installations. Releases before v1.6.5 send none.
- The service sends no IP address, but every HTTPS request has a source address, and Better Stack records the one a report arrives from. Turn reporting off if that is not acceptable.
- Audio, transcripts, file names and task payloads are never attached.
- Rejection warnings omit local paths. The scrubber also removes paths starting with `./` or `../` and their Windows equivalents.
- Analytics delivery to Logs still runs when the Errors SDK raises an exception.
