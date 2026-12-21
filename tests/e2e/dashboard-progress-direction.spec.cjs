const { test, expect, devices } = require("@playwright/test");

const active = '#task-list .task-card[data-task-id="asr-1"]';
const bars = [
  "#app-cpu-bar", "#sys-cpu-bar", "#app-mem-bar", "#sys-mem-bar",
  `${active} .progress-bar`, '#task-list [data-task-id="dl-1"] .progress-bar',
];

// Finish in-flight status polling before Playwright disposes the response context.
test.afterEach(async ({ page }) => {
  await page.unrouteAll({ behavior: "wait" });
});

async function openDashboard(page, request, dir) {
  await request.post("/__reset");
  let percent = 25;
  // Exercise the shipped English document unchanged. Only the RTL variant needs an override.
  if (dir === "rtl") {
    await page.route("**/dashboard", async (route) => {
      const response = await route.fetch();
      const html = await response.text();
      await route.fulfill({ response, body: html.replace(/<html[^>]*>/i, '<html lang="ar" dir="rtl">') });
    });
  }
  await page.route("**/status*", async (route) => {
    const response = await route.fetch();
    const data = await response.json();
    Object.assign(data.system, {
      app_cpu_percent: percent, cpu_percent: percent, memory_percent: percent,
      app_memory_gb: data.system.memory_total_gb * percent / 100,
      memory_used_gb: data.system.memory_total_gb * percent / 100,
    });
    const task = data.tasks.find((item) => item.task_id === "asr-1");
    task.progress = percent;
    task.filename = dir === "rtl" ? "English العربية.mp4" : "العربية English.mp4";
    data.tasks.find((item) => item.task_id === "dl-1").progress = percent;
    await route.fulfill({ response, json: data });
  });
  await page.goto("/dashboard");
  await expect(page.locator("html")).toHaveCSS("direction", dir);
  await expect(page.locator("html")).toHaveAttribute("lang", dir === "rtl" ? "ar" : "en");
  await expect(page.locator(active)).toContainText(dir === "rtl" ? "English العربية.mp4" : "العربية English.mp4");
  return async (next = 75) => {
    percent = next;
    await page.evaluate(() => window.updateStats());
  };
}

test.describe("Dashboard direction changes", () => {
  // An RTL browser locale must not reverse the English UI. A translator can then
  // change the document direction without reloading or replacing any task cards.
  test.use({ locale: "he-IL", reducedMotion: "reduce" });
  test("anchors empty and full bars through live language switches", async ({ page, request }) => {
    const update = await openDashboard(page, request, "ltr");
    await update(0);
    await expectGeometry(page, "ltr", 0);
    for (const [lang, dir] of [["he", "rtl"], ["ro", "ltr"]]) {
      await page.evaluate(({ lang, dir }) => {
        document.documentElement.lang = lang;
        document.documentElement.dir = dir;
      }, { lang, dir });
      await update(35);
      await expectGeometry(page, dir, 35);
      const label = page.locator(`${active} .progress-text`);
      await expect(label).toHaveText("35");
      await expect(label).toHaveCSS("direction", "ltr");
      await update(100);
      await expectGeometry(page, dir, 100);
    }
  });
});

async function expectGeometry(page, dir, percent) {
  const start = dir === "rtl" ? "right" : "left";
  const end = dir === "rtl" ? "left" : "right";
  await expect.poll(() => page.evaluate(({ selectors, start, end, dir, percent }) => {
    return selectors.filter((selector) => {
      const bar = document.querySelector(selector);
      if (!bar) return true;
      const track = bar.parentElement;
      const fill = bar.getBoundingClientRect();
      const bounds = track.getBoundingClientRect();
      const stop = getComputedStyle(track, "::after");
      return bounds.width === 0 || getComputedStyle(bar).direction !== dir ||
        Math.abs(fill[start] - bounds[start]) > 1 || Math.abs(fill.width - bounds.width * percent / 100) > 1 ||
        stop.content === "none" || stop.position !== "absolute" || stop[end] !== "0px" || parseFloat(stop.width) <= 0;
    });
  }, { selectors: bars, start, end, dir, percent })).toEqual([]);
}

async function checkDevice(page, project) {
  const profile = devices[project.metadata.deviceName];
  if (!profile) return;
  // Keep the entire device preset. A viewport resize alone does not emulate touch or density.
  expect(page.viewportSize()).toEqual(profile.viewport);
  const actual = await page.evaluate(() => ({
    userAgent: navigator.userAgent,
    density: window.devicePixelRatio,
  }));
  expect(actual.userAgent).toBe(profile.userAgent);
  expect(actual.density).toBeCloseTo(profile.deviceScaleFactor);
}

async function checkTouch(page, project) {
  if (!devices[project.metadata.deviceName]?.hasTouch) return;
  // WebKit can deliver emulated touch events while reporting zero maxTouchPoints.
  // Check an actual tap on a non-interactive element instead of inferring support.
  const heading = page.locator("#app-name");
  await heading.evaluate((node) => {
    node.addEventListener("touchstart", () => { node.dataset.touched = "yes"; }, { once: true });
  });
  await heading.tap();
  await expect(heading).toHaveAttribute("data-touched", "yes");
}

for (const [size, width] of [["desktop", 1366], ["mobile", 390]]) {
  for (const dir of ["ltr", "rtl"]) {
    test(`Dashboard progress grows from the ${dir} start edge on ${size}`, { tag: `@${size}` }, async ({ page, request }, testInfo) => {
      if (!testInfo.project.metadata.deviceName) await page.setViewportSize({ width, height: 900 });
      await page.emulateMedia({ reducedMotion: "no-preference" });
      const grow = await openDashboard(page, request, dir);
      // Mobile WebKit applies the document's viewport scale only after navigation.
      await checkDevice(page, testInfo.project);
      await checkTouch(page, testInfo.project);
      await expectGeometry(page, dir, 25);
      await grow();
      await expectGeometry(page, dir, 75);

      const pulse = page.locator(`${active} .progress-bar.pulse`);
      await expect(pulse).toHaveCSS("animation-name", "m3e-wave");
      await expect(pulse).toHaveCSS("animation-direction", dir === "rtl" ? "reverse" : "normal");
      // Sample the same cycle at fixed times, independent of frame rate or test scheduling.
      // WebKit can expose the computed name a frame before the animation object.
      await expect.poll(() => pulse.evaluate((bar) => {
        const wave = bar.getAnimations().find((item) => item.animationName === "m3e-wave");
        if (!wave) return null;
        wave.pause();
        const position = (fraction) => {
          wave.currentTime = wave.effect.getTiming().duration * fraction;
          return parseFloat(getComputedStyle(bar).maskPosition);
        };
        const first = position(0.25);
        return Math.sign(position(0.75) - first);
      })).toBe(dir === "rtl" ? -1 : 1);
      await page.emulateMedia({ reducedMotion: "reduce" });
      await expect.poll(() => pulse.evaluate((bar) => bar.getAnimations().some((animation) =>
        animation.effect.getComputedTiming().activeDuration > 1))).toBe(false);
      await expectGeometry(page, dir, 75);
    });
  }
}
