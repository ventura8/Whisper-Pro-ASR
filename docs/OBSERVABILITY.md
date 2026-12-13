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
| `SENTRY_PROFILES_SAMPLE_RATE` | `0.0` | Profiling sample rate for traced transactions, clamped to 0-1. |

Each event is tagged with the release `whisper-pro-asr@<VERSION>`. At startup, global tags `engine`, `device` and `build_target` are set, so every crash shows which accelerator path it happened on. Stack traces are attached to `logger.error` messages too, and the last 100 log lines are kept as breadcrumbs. `uvicorn.access` is ignored.

## What is captured

- **Crashes**: unhandled FastAPI exceptions and `logger.error(...)` records, through the SDK's default FastAPI and logging integrations.
- **Analytics events**: the catalog below. Each event is a Sentry message whose `event` tag holds the event name, plus one tag per property.
- **Dashboard errors**: uncaught JS errors and unhandled promise rejections. `dashboard/core/error_reporter.js` sends them to `POST /system/client-error`, which caps the body at 4 KB. The browser never sees the DSN, and reports are limited to 10 per page load.

## Event catalog

The single source is `error_reporting.EVENTS`. `capture_event()` rejects any name that is not in it, so this list stays complete.

| Event | Level | Properties | Emitted from |
| --- | --- | --- | --- |
| `app.started` | info | `version`, `engine`, `device` | `whisper_pro_asr.lifespan` |
| `task.completed` | info | none | `model_manager` on task success |
| `task.failed` | error | `status_code`, `context` | `scheduler.task_helpers.record_task_failure` |
| `engine.init_failed` | error | `engine`, `unit`, `error` (exception class) | `runtime.init_failures.record_init_failure` |
| `engine.device_unavailable` | warning | `family` | `openvino_resolver.mark_openvino_family_unavailable` |
| `dashboard.js_error` | error | `kind`, `message` (200 chars max), `page` | `POST /system/client-error` |

To add an event, add it to `EVENTS`, add a row to this table, and add a test.

## Privacy

- `send_default_pii=False`. The `before_send` hook removes request bodies, cookies, query strings and user/IP data. It also replaces auth headers and any key containing `token`, `api_key`, `authorization`, `cookie` or `dsn` with `[scrubbed]`.
- Audio, transcripts, file names and task payloads are never attached.
