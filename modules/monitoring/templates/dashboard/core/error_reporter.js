// Forwards uncaught UI errors to POST /system/client-error, which relays them to
// Sentry as the `dashboard.js_error` event (a no-op server-side when SENTRY_DSN is
// unset). Only the kind, a short message and the page path are sent -- never task
// data, transcripts or keys. Rate-limited so a render loop cannot flood the server.
const ERROR_REPORT_LIMIT = 10;
let errorReportsSent = 0;

function buildErrorReport(kind, message, page) {
  return {
    kind: String(kind || "error").slice(0, 32),
    message: String(message || "").slice(0, 200),
    page: String(page || "").slice(0, 64),
  };
}

function sendErrorReport(kind, message) {
  if (errorReportsSent >= ERROR_REPORT_LIMIT || typeof fetch !== "function") {
    return false;
  }
  errorReportsSent += 1;
  const page = typeof location === "undefined" ? "" : location.pathname;
  fetch("/system/client-error", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(buildErrorReport(kind, message, page)),
    keepalive: true,
  }).catch(() => {});
  return true;
}

function installErrorReporter(target) {
  if (!target || typeof target.addEventListener !== "function") {
    return false;
  }
  target.addEventListener("error", (event) => sendErrorReport("error", event && event.message));
  target.addEventListener("unhandledrejection", (event) => {
    const reason = event && event.reason;
    sendErrorReport("unhandledrejection", reason && reason.message ? reason.message : reason);
  });
  return true;
}

installErrorReporter(typeof window === "undefined" ? null : window);
