# Observability: Sentry Crash Reporting and Analytics Events

Whisper Pro ASR can send crashes and product-analytics events to [Sentry](https://sentry.io).
It is **off by default** and turns on only when `SENTRY_DSN` is set. The code is in
`modules/monitoring/error_reporting.py`, and the `sentry-sdk` package is imported only when needed.

## Configuration

| Variable | Default | Meaning |
| --- | --- | --- |
| `SENTRY_DSN` | *(unset)* | The project DSN. If it is unset, nothing is sent. |
| `SENTRY_ENVIRONMENT` | `production` | Sentry environment tag. |
| `SENTRY_TRACES_SAMPLE_RATE` | `0.0` | Performance-tracing sample rate, clamped to 0-1. |
| `SENTRY_PROFILES_SAMPLE_RATE` | `0.0` | Profile session sample rate (`profile_session_sample_rate` in sentry-sdk 3.x), clamped to 0-1. |

Each event is tagged with the release `whisper-pro-asr@<VERSION>`. At startup, global tags `engine`, `device` and `build_target` are set, so every crash shows which accelerator path it happened on. Stack traces are attached to `logger.error` messages too. An explicit `LoggingIntegration(level=None, breadcrumb_level=INFO, event_level=ERROR)` keeps the last 100 INFO+ log lines as breadcrumbs and sends ERROR+ records as events. `level=None` keeps the Sentry Logs channel off, because it has no redaction hook. `uvicorn.access` is excluded from both. `uvicorn.access` is ignored.

## What is captured

- **Crashes**: unhandled FastAPI exceptions and `logger.error(...)` records, through the SDK's FastAPI integration and the logging integration configured above. If `sdk.init()` itself fails, an error is logged and the service starts without reporting.
- **Analytics events**: the catalog below. Each event is a Sentry message whose `event` tag holds the event name, plus one tag per property.
- **Dashboard errors**: uncaught JS errors and unhandled promise rejections. `dashboard/core/error_reporter.js` sends them to `POST /system/client-error`, which reads at most 4 KB of body (bounded while streaming, not after buffering), rejects malformed or over-deep JSON, and forwards at most 30 reports per minute process-wide. The browser never sees the DSN, and reports are limited to 10 per page load.

## Event catalog

The single source is `error_reporting.EVENTS`. `capture_event()` rejects any name that is not in it, so this list stays complete.

| Event | Level | Properties | Emitted from |
| --- | --- | --- | --- |
| `app.started` | info | `version`, `engine`, `device` | `whisper_pro_asr.lifespan` |
| `task.completed` | info | none | `model_manager` on task success |
| `task.failed` | error | `status_code`, `context` | `scheduler.task_helpers.record_task_failure` |
| `engine.init_failed` | error | `engine`, `unit`, `error` (exception class) | `runtime.init_failures.record_init_failure` |
| `engine.device_unavailable` | warning | `family` | `openvino_resolver.mark_openvino_family_unavailable` |
| `dashboard.js_error` | error | `kind` (`error` / `unhandledrejection`), `page` (`dashboard` / `analytics`, mapped from the path); any other value is sent as `other`, and the message is never sent | `POST /system/client-error` |

To add an event, add it to `EVENTS`, add a row to this table, and add a test.

## Privacy

- `data_collection` turns off user info, HTTP bodies and stack-frame local variables (sentry-sdk 3.x replaced `send_default_pii` with this). The `before_send` hook removes request bodies, cookies, query strings and user/IP data. Request headers are cut down to `Accept`, `Content-Type` and `Content-Length`, so client IPs in `X-Forwarded-For` / `X-Real-IP`, auth headers and the user agent never leave the process. It also replaces any extra key containing `token`, `api_key`, `authorization`, `cookie` or `dsn` with `[scrubbed]`.
- `before_send` and `before_breadcrumb` also redact absolute paths (`[path]`, including ones with spaces up to the file extension), bare media/subtitle file names (`[file]`), IP addresses (`[ip]`, IPv4 and full or compressed IPv6) and `key=value` secrets from breadcrumb messages, exception values and log messages. Every tag value goes through the same `redact()`, and `[Security Audit]` lines (client IP, user agent) never become breadcrumbs. Source paths and upload file names are logged at DEBUG only, which never reaches Sentry.
- Audio, transcripts, file names and task payloads are never attached.
