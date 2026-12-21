const { defineConfig, devices } = require("@playwright/test");

const directionSpec = "**/dashboard-progress-direction.spec.cjs";

function directionProfile(name) {
  const device = devices[name];
  return {
    name,
    testMatch: directionSpec,
    grep: device.isMobile ? /@mobile/ : /@desktop/,
    metadata: { deviceName: name },
    use: { ...device, browserName: device.defaultBrowserType },
  };
}

module.exports = defineConfig({
  testDir: "tests/e2e",
  // tests/e2e/real/** is a separate project (playwright.real.config.cjs) that runs
  // against the real FastAPI app instead of this suite's fixture mock server.
  testIgnore: "real/**",
  timeout: 30_000,
  expect: { timeout: 5_000 },
  fullyParallel: false,
  retries: process.env.CI ? 1 : 0,
  workers: 1,
  projects: [
    { name: "chromium", use: { browserName: "chromium" } },
    ...["firefox", "webkit"].map((browserName) => ({
      name: browserName,
      testMatch: directionSpec,
      use: { browserName },
    })),
    ...["Desktop Edge", "Desktop Safari", "iPhone 16", "iPad Pro 11", "Pixel 8"].map(directionProfile),
  ],
  reporter: process.env.CI
    ? [["list", { printSteps: true }], ["html", { open: "never" }]]
    : [["list", { printSteps: true }]],
  use: {
    baseURL: "http://127.0.0.1:9614",
    browserName: "chromium",
    headless: true,
    trace: "retain-on-failure",
    screenshot: "only-on-failure",
    video: "retain-on-failure",
  },
  webServer: {
    command: "node tests/e2e/dashboard-fixture-server.cjs",
    url: "http://127.0.0.1:9614/healthz",
    timeout: 30_000,
    reuseExistingServer: !process.env.CI,
  },
});
