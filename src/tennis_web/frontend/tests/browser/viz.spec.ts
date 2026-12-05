import { expect, type Locator, type Page, test } from "@playwright/test";

/**
 * The 3D parts on the development pages (/dev/viz, demo builds only), drawn
 * with WebGL (SwiftShader in CI). Screenshots, the frame-rate measurement and
 * a short recording land in test-results/ (the CI artifact).
 */
const PAGES = [
  { name: "court", path: "/dev/viz", heading: "コートと視点" },
  { name: "trajectories", path: "/dev/viz/trajectories", heading: "ボールの軌道" },
  { name: "serve", path: "/dev/viz/serve", heading: "サーブの比較" },
  { name: "positions", path: "/dev/viz/positions", heading: "選手の位置の分布" },
  { name: "pose", path: "/dev/viz/pose", heading: "体の姿勢（関節の骨格）" },
];

function collectErrors(page: Page) {
  const errors: string[] = [];
  page.on("console", (m) => {
    if (m.type() === "error") errors.push(m.text());
  });
  page.on("pageerror", (e) => errors.push(String(e)));
  return errors;
}

async function ready(page: Page, path: string) {
  await page.goto(path);
  const frame = page.getByTestId("viz-frame").first();
  await expect(frame).toHaveAttribute("data-viz-phase", "ready", { timeout: 30_000 });
  return frame;
}

/** Waits until the canvas stops changing (camera moves settle, demand frames flush). */
async function settledShot(target: Locator) {
  let previous = await target.screenshot();
  for (let i = 0; i < 20; i++) {
    await target.page().waitForTimeout(250);
    const next = await target.screenshot();
    if (next.equals(previous)) return next;
    previous = next;
  }
  throw new Error("The canvas kept changing");
}

for (const screen of PAGES) {
  test(`${screen.name} part draws in 3D without console errors`, async ({ page }, info) => {
    const errors = collectErrors(page);
    const frame = await ready(page, screen.path);
    await expect(page.getByRole("heading", { name: screen.heading, exact: true })).toBeVisible();
    await expect(frame).toHaveAttribute("data-draw-calls", /\d+/);
    await expect(page.getByTestId("viz-fallback")).toHaveCount(0);
    await settledShot(page.getByTestId("viz-canvas-host").first());
    await page.screenshot({ path: info.outputPath(`${info.project.name}-viz-${screen.name}.png`), fullPage: true });
    expect(errors).toEqual([]);
  });
}

test("the development pages are marked noindex", async ({ page }) => {
  await page.goto("/dev/viz");
  await expect(page.locator('meta[name="robots"]')).toHaveAttribute("content", /noindex/);
});

test("trajectories: the counts are shown and a selected shot opens its point", async ({ page }) => {
  await ready(page, "/dev/viz/trajectories");
  const coverage = page.getByTestId("coverage-note");
  await expect(coverage).toContainText("表示 100本");
  // Every shot that is not drawn is counted with its reason.
  await page.getByRole("group", { name: "本数" }).getByRole("button", { name: "すべて" }).click();
  await expect(page.getByTestId("viz-frame").first()).toHaveAttribute("data-viz-phase", "ready", { timeout: 30_000 });
  await expect(page.getByTestId("coverage-note")).toContainText("描けない");

  await page.getByRole("button", { name: "一覧の先頭から順に見る" }).click();
  const card = page.getByTestId("selection-card");
  await expect(card).toBeVisible();
  await expect(card).toContainText("色の組");
  await expect(card).toContainText("1 / ");
  await card.getByRole("button", { name: "次へ" }).click();
  await expect(card).toContainText("2 / ");
  // The demo points have no video: the card says so before the point page opens.
  await expect(card).toContainText("このポイントの映像はありません");
  await card.getByRole("button", { name: "このポイントを開く" }).click();
  await expect(page).toHaveURL(/\/matches\/demo-001\/points\?point=/);
  await expect(page.getByRole("heading", { name: "ポイントを1つずつ見る" })).toBeVisible();
});

test("trajectories: hovering and clicking a line in the canvas picks one shot", async ({ page }, info) => {
  test.skip(info.project.name !== "pc", "pointer hover is a desktop interaction");
  await ready(page, "/dev/viz/trajectories");
  const host = page.getByTestId("viz-canvas-host");
  const box = await host.boundingBox();
  if (!box) throw new Error("no canvas host");
  let hovered = false;
  for (let dx = -90; dx <= 90 && !hovered; dx += 6) {
    await page.mouse.move(box.x + box.width / 2 + dx, box.y + box.height * 0.55);
    hovered = await page
      .getByTestId("hover-note")
      .waitFor({ timeout: 120 })
      .then(() => true)
      .catch(() => false);
  }
  expect(hovered).toBe(true);
  await page.mouse.down();
  await page.mouse.up();
  await expect(page.getByTestId("selection-card")).toBeVisible();
  await page.screenshot({ path: info.outputPath("pc-viz-trajectories-selected.png") });
});

test("a view preset moves the camera, at once when motion is reduced", async ({ page }) => {
  await page.emulateMedia({ reducedMotion: "reduce" });
  await ready(page, "/dev/viz/trajectories");
  const host = page.getByTestId("viz-canvas-host");
  const before = await settledShot(host);
  await page.getByRole("group", { name: "視点" }).getByRole("button", { name: "真上" }).click();
  await page.waitForTimeout(150);
  const right = await host.screenshot();
  await page.waitForTimeout(800);
  const later = await host.screenshot();
  expect(right.equals(before)).toBe(false);
  // No animated move: the first frame after the press is already the final one.
  expect(later.equals(right)).toBe(true);
});

test("pose: playback never starts by itself and the slider moves the skeleton", async ({ page }) => {
  await page.emulateMedia({ reducedMotion: "reduce" });
  await ready(page, "/dev/viz/pose");
  await expect(page.getByText("「視差効果を減らす」が有効なため、自動では動かしません。")).toBeVisible();
  const slider = page.getByRole("slider");
  const start = await slider.inputValue();
  await page.waitForTimeout(800);
  expect(await slider.inputValue()).toBe(start);
  const host = page.getByTestId("viz-canvas-host");
  const before = await settledShot(host);
  await slider.fill("0.3");
  await expect(page.getByText("+0.30 秒")).toBeVisible();
  expect((await settledShot(host)).equals(before)).toBe(false);
  // The occluded arm of the late swing is counted, not drawn.
  await slider.fill("-0.1");
  await expect(page.getByText("21/24関節", { exact: true })).toBeVisible();
  await expect(page.getByText("24/24関節", { exact: true })).toBeVisible();
});

test("serve: four labelled panels, and an overlay with the unresolved group", async ({ page }) => {
  await ready(page, "/dev/viz/serve");
  const labels = page.getByTestId("serve-grid-labels");
  for (const text of ["デュース・得点", "デュース・失点", "アド・得点", "アド・失点"]) await expect(labels).toContainText(text);
  await page.getByRole("group", { name: "並べ方" }).getByRole("button", { name: "重ねる" }).click();
  await expect(page.getByTestId("serve-grid-labels")).toHaveCount(0);
  await expect(page.getByText("勝敗が未確定")).toBeVisible();
  await expect(page.getByRole("group", { name: "サイド" })).toBeVisible();
});

test("positions: points and density share one scale and every missing sample is counted", async ({ page }) => {
  await ready(page, "/dev/viz/positions");
  await expect(page.getByTestId("position-panel-labels")).toBeVisible();
  await expect(page.getByTestId("coverage-note")).toContainText("点");
  await page.getByRole("group", { name: "表示" }).getByRole("button", { name: "密度", exact: true }).click();
  await expect(page.getByText("推定した位置")).toBeVisible();
});

test("touch screens scroll the page until the user turns on 3D control", async ({ page }, info) => {
  test.skip(info.project.name !== "sp", "touch only");
  await ready(page, "/dev/viz/trajectories");
  const canvas = page.getByTestId("viz-canvas-host").locator("canvas");
  const touchAction = () => canvas.evaluate((el) => getComputedStyle(el).touchAction);
  expect(await touchAction()).toBe("pan-y");
  await page.getByRole("button", { name: "3Dを動かす" }).click();
  expect(await touchAction()).toBe("none");
  await page.getByRole("button", { name: "操作を終える" }).click();
  expect(await touchAction()).toBe("pan-y");
});

test("frame rate while orbiting (recorded, sp with 4x CPU slowdown)", async ({ page }, info) => {
  test.setTimeout(120_000);
  const results: Record<string, unknown> = {};
  if (info.project.name === "sp") {
    const cdp = await page.context().newCDPSession(page);
    await cdp.send("Emulation.setCPUThrottlingRate", { rate: 4 });
  }
  for (const { name, path } of [
    { name: "trajectories-100", path: "/dev/viz/trajectories" },
    { name: "serve-grid", path: "/dev/viz/serve" },
    { name: "positions", path: "/dev/viz/positions" },
    { name: "pose", path: "/dev/viz/pose" },
  ]) {
    const frame = await ready(page, path);
    await page.getByRole("button", { name: "4秒回して計測" }).click();
    await expect(frame).toHaveAttribute("data-bench", /fps/, { timeout: 20_000 });
    results[name] = {
      firstFrameMs: Number(await frame.getAttribute("data-first-frame-ms")),
      drawCalls: Number(await frame.getAttribute("data-draw-calls")),
      triangles: Number(await frame.getAttribute("data-triangles")),
      orbit: JSON.parse((await frame.getAttribute("data-bench")) ?? "null"),
    };
  }
  const body = JSON.stringify({ project: info.project.name, renderer: "SwiftShader (software)", cpuThrottle: info.project.name === "sp" ? 4 : 1, results }, null, 2);
  await info.attach("viz-perf", { body, contentType: "application/json" });
  const { writeFile } = await import("node:fs/promises");
  await writeFile(info.outputPath(`${info.project.name}-viz-perf.json`), body);
  for (const r of Object.values(results)) expect((r as { orbit: { frames: number } }).orbit.frames).toBeGreaterThan(0);
});
