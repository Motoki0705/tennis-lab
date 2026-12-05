import { writeFile } from "node:fs/promises";

import { expect, test, type Page } from "@playwright/test";

import { parseAppUrl } from "../../src/lib/app-url";
import { stageLayout } from "../../src/lib/stage-layout";

// The same value the build wrote into the page.
const APP_URL = parseAppUrl(process.env.NEXT_PUBLIC_TENNIS_WEB_APP_URL);
const HEADING = "映像から、試合を3Dで読み解く。";

function collectErrors(page: Page) {
  const errors: string[] = [];
  page.on("console", (m) => {
    if (m.type() === "error") errors.push(m.text());
  });
  page.on("pageerror", (e) => errors.push(String(e)));
  return errors;
}

async function openHome(page: Page) {
  await page.goto("/");
  await expect(page.getByRole("heading", { name: HEADING })).toBeVisible();
  await expect(page.getByTestId("stage")).toHaveAttribute("data-rally", "loaded");
}

type Area = { x: number; y: number; width: number; height: number };
type Fade = [number, number, number, number];

/**
 * The screen area (CSS pixels) where the scene with `fade` draws nothing, so only the other
 * scene can change it. A fade [dirX, dirY, start, end] is zero where dot(q, dir) <= start,
 * with q in [0, 1] and y up (see stage-layout.ts).
 */
function areaOutside([dx, dy, start]: Fade, width: number, height: number): Area {
  if (dy === 0) {
    return dx > 0
      ? { x: 0, y: 0, width: width * start, height }
      : { x: width * -start, y: 0, width: width * (1 + start), height };
  }
  return dy > 0
    ? { x: 0, y: height * (1 - start), width, height: height * start }
    : { x: 0, y: 0, width, height: height * (1 + start) };
}

/** Browser frames per second over `ms`; the stage draws once per frame while animating. */
function measureFps(page: Page, ms: number) {
  return page.evaluate(
    (duration) =>
      new Promise<number>((resolve) => {
        let frames = 0;
        let start = 0;
        const tick = (now: number) => {
          if (start === 0) start = now;
          else frames += 1;
          if (now - start < duration) requestAnimationFrame(tick);
          else resolve((frames * 1000) / (now - start));
        };
        requestAnimationFrame(tick);
      }),
    ms,
  );
}

test("the home page renders the stage without console errors", async ({ page }, info) => {
  const errors = collectErrors(page);
  await openHome(page);
  await expect(page.getByTestId("stage")).toHaveAttribute("data-frameloop", "always");
  // Let the intro fades finish so the screenshot shows the settled composition.
  await page.waitForTimeout(3500);
  await page.screenshot({ path: info.outputPath(`${info.project.name}-home.png`) });

  // Each scene must move on its own: compare the areas only one of them can reach.
  const { width, height } = page.viewportSize()!;
  const layout = stageLayout(width, height);
  const areas = {
    ribbon: areaOutside(layout.rally.fade, width, height),
    rally: areaOutside(layout.ribbon.fade, width, height),
  };
  const shoot = async () => ({
    ribbon: await page.screenshot({ clip: areas.ribbon }),
    rally: await page.screenshot({ clip: areas.rally }),
  });
  const before = await shoot();
  const fps = await measureFps(page, 3000);
  const after = await shoot();
  expect(before.ribbon.equals(after.ribbon), "the ribbon moves").toBe(false);
  expect(before.rally.equals(after.rally), "the rally moves").toBe(false);
  const renderer = await page.evaluate(() => {
    const gl = document.createElement("canvas").getContext("webgl2");
    const debug = gl?.getExtension("WEBGL_debug_renderer_info");
    return debug ? String(gl!.getParameter(debug.UNMASKED_RENDERER_WEBGL)) : "unknown";
  });
  const record = { project: info.project.name, fps: Math.round(fps * 10) / 10, seconds: 3, renderer };
  await writeFile(info.outputPath(`${info.project.name}-frame-rate.json`), JSON.stringify(record, null, 2));
  console.log(`frame rate ${JSON.stringify(record)}`);
  expect(errors).toEqual([]);
});

test("the top-right link opens the app", async ({ page }) => {
  await page.route(`${APP_URL}**`, (route) =>
    route.fulfill({ contentType: "text/html", body: "<title>Tennis Web app</title>" }),
  );
  await openHome(page);
  const link = page.getByRole("link", { name: "アプリを開く" });
  await expect(link).toHaveAttribute("href", APP_URL);
  await link.click();
  await expect(page).toHaveURL(APP_URL);
  await expect(page).toHaveTitle("Tennis Web app");
});

test("the credits page names the body models and links their license", async ({ page }, info) => {
  const errors = collectErrors(page);
  await openHome(page);
  await page.getByRole("link", { name: "Credits" }).click();
  await expect(page).toHaveURL(/\/credits$/);
  await expect(page.getByRole("heading", { name: "Credits", level: 1 })).toBeVisible();
  await expect(page.getByText(/courtesy of the Max Planck Institute for Intelligent Systems/)).toBeVisible();
  await expect(page.getByRole("link", { name: "https://creativecommons.org/licenses/by/4.0/" })).toBeVisible();
  await page.screenshot({ path: info.outputPath(`${info.project.name}-credits.png`), fullPage: true });

  const notice = await page.request.get("/scene/ATTRIBUTION.txt");
  expect(notice.ok()).toBe(true);
  expect(await notice.text()).toContain("CC BY 4.0: https://creativecommons.org/licenses/by/4.0/");
  await page.getByRole("link", { name: "← Tennis Lab" }).click();
  await expect(page.getByRole("heading", { name: HEADING })).toBeVisible();
  expect(errors).toEqual([]);
});

test.describe("reduced motion", () => {
  test.use({ reducedMotion: "reduce" });

  test("draws one still frame and stops", async ({ page }, info) => {
    const errors = collectErrors(page);
    await openHome(page);
    await expect(page.getByTestId("stage")).toHaveAttribute("data-frameloop", "demand");
    await page.waitForTimeout(500);
    const canvas = page.locator("canvas");
    const first = await canvas.screenshot();
    await page.waitForTimeout(1500);
    expect((await canvas.screenshot()).equals(first)).toBe(true);
    await page.screenshot({ path: info.outputPath(`${info.project.name}-reduced-motion.png`) });
    expect(errors).toEqual([]);
  });
});

test.describe("before the 3D stage loads", () => {
  test.use({ javaScriptEnabled: false });

  test("the static HTML already shows the heading and the link", async ({ page }, info) => {
    await page.goto("/");
    await expect(page.getByRole("heading", { name: HEADING })).toBeVisible();
    await expect(page.getByRole("link", { name: "アプリを開く" })).toHaveAttribute("href", APP_URL);
    await page.screenshot({ path: info.outputPath(`${info.project.name}-no-script.png`), animations: "disabled" });
  });
});

test("records a few seconds of the animated stage", async ({ browser }, info) => {
  // Video needs its own context; it takes the project's screen so phones are recorded too.
  const { baseURL, viewport, deviceScaleFactor, isMobile, hasTouch } = info.project.use;
  const size = info.project.name === "pc" ? { width: 960, height: 600 } : viewport!;
  const context = await browser.newContext({
    baseURL,
    viewport,
    deviceScaleFactor,
    isMobile,
    hasTouch,
    recordVideo: { dir: info.outputPath("video"), size },
  });
  const page = await context.newPage();
  await openHome(page);
  await page.waitForTimeout(6000);
  await context.close();
});
