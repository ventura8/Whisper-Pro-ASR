/* global describe, it, expect, vi */
const { loadScriptInContext, evalInContext } = require("./helpers");

const SCRIPT = "modules/monitoring/templates/dashboard/core/error_reporter.js";

function load(extras = {}) {
  return loadScriptInContext(SCRIPT, extras);
}

describe("error_reporter.js", () => {
  it("normalises a report and never includes the message", () => {
    const ctx = load();
    const report = evalInContext(ctx, `buildErrorReport(null, "x".repeat(500), "/dashboard")`);
    expect(report.kind).toBe("error");
    expect(report).not.toHaveProperty("message");
    expect(report.page).toBe("/dashboard");
  });

  it("posts to the client-error endpoint and stops at the rate limit", () => {
    const fetchMock = vi.fn(() => Promise.resolve({}));
    const ctx = load({ fetch: fetchMock, location: { pathname: "/analytics" } });
    for (let i = 0; i < 12; i += 1) {
      evalInContext(ctx, `sendErrorReport("error", "boom")`);
    }
    expect(fetchMock).toHaveBeenCalledTimes(10);
    const [url, init] = fetchMock.mock.calls[0];
    expect(url).toBe("/system/client-error");
    expect(JSON.parse(init.body)).toEqual({ kind: "error", page: "/analytics" });
  });

  it("does nothing without fetch", () => {
    const ctx = load();
    expect(evalInContext(ctx, `sendErrorReport("error", "x")`)).toBe(false);
  });

  it("wires error and unhandledrejection listeners", () => {
    const listeners = {};
    const fetchMock = vi.fn(() => Promise.resolve({}));
    const target = { addEventListener: (name, fn) => { listeners[name] = fn; } };
    const ctx = load({ fetch: fetchMock, window: target });
    expect(Object.keys(listeners).sort()).toEqual(["error", "unhandledrejection"]);
    listeners.error({ message: "e1" });
    listeners.unhandledrejection({ reason: new Error("r1") });
    listeners.unhandledrejection({ reason: "plain" });
    expect(fetchMock).toHaveBeenCalledTimes(3);
    const kinds = fetchMock.mock.calls.map(([, init]) => JSON.parse(init.body).kind);
    expect(kinds).toEqual(["error", "unhandledrejection", "unhandledrejection"]);
    expect(evalInContext(ctx, "installErrorReporter(null)")).toBe(false);
  });
});
