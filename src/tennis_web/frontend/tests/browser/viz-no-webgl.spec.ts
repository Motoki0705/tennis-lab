import { expect, type Page, test } from "@playwright/test";

/**
 * Without WebGL every part falls back to its 2D view from the same props, says
 * why, and keeps selection and the video link working.
 */
test.use({ launchOptions: { args: ["--disable-webgl", "--disable-3d-apis"] } });

const PAGES = [
  { name: "court", path: "/dev/viz", stand: null },
  { name: "trajectories", path: "/dev/viz/trajectories", stand: "trajectory-top-view" },
  { name: "serve", path: "/dev/viz/serve", stand: "trajectory-top-view" },
  { name: "positions", path: "/dev/viz/positions", stand: "position-top-view" },
  { name: "pose", path: "/dev/viz/pose", stand: "pose-back-view" },
];

function collectErrors(page: Page) {
  const errors: string[] = [];
  page.on("console", (m) => {
    if (m.type() === "error") errors.push(m.text());
  });
  page.on("pageerror", (e) => errors.push(String(e)));
  return errors;
}

async function fallback(page: Page, path: string) {
  await page.goto(path);
  const frame = page.getByTestId("viz-frame").first();
  await expect(frame).toHaveAttribute("data-viz-phase", "no_webgl");
  await expect(page.getByText(/^この端末・ブラウザでは3D表示（WebGL）を使えないため、(上|後ろ)から見た図で表示しています。$/).first()).toBeVisible();
  await expect(page.locator("canvas")).toHaveCount(0);
  // Nothing to retry: the browser has no WebGL.
  await expect(page.getByRole("button", { name: "3Dをもう一度試す" })).toHaveCount(0);
  return frame;
}

for (const screen of PAGES) {
  test(`${screen.name} part falls back to 2D without WebGL`, async ({ page }, info) => {
    const errors = collectErrors(page);
    await fallback(page, screen.path);
    if (screen.stand) await expect(page.getByTestId(screen.stand).first()).toBeVisible();
    await page.screenshot({ path: info.outputPath(`${info.project.name}-viz-nowebgl-${screen.name}.png`), fullPage: true });
    expect(errors).toEqual([]);
  });
}

test("without WebGL a shot can still be picked on the 2D view and its point opened", async ({ page }) => {
  await fallback(page, "/dev/viz/trajectories");
  const view = page.getByTestId("trajectory-top-view");
  await view.locator("g.cursor-pointer").first().click();
  const card = page.getByTestId("selection-card");
  await expect(card).toBeVisible();
  await card.getByRole("button", { name: "このポイントを開く" }).click();
  await expect(page).toHaveURL(/\/matches\/demo-001\/points\?point=/);
});

test("without WebGL the serve grid keeps its four labelled panels and the pose its slider", async ({ page }) => {
  await fallback(page, "/dev/viz/serve");
  for (const text of ["デュース・得点", "デュース・失点", "アド・得点", "アド・失点"]) {
    await expect(page.locator("figcaption", { hasText: text })).toBeVisible();
  }
  await fallback(page, "/dev/viz/pose");
  await page.getByRole("slider").fill("0.3");
  await expect(page.getByText("+0.30 秒")).toBeVisible();
});

test("without WebGL the position display switches between points and density", async ({ page }) => {
  await fallback(page, "/dev/viz/positions");
  const view = page.getByTestId("position-top-view").first();
  const legend = page.getByTestId("position-legend");
  const choose = (name: string) => page.getByRole("group", { name: "表示" }).getByRole("button", { name, exact: true }).click();
  await expect(view.getByTestId("density-cells")).toHaveCount(1);
  await expect(view.getByTestId("position-marks")).toHaveCount(1);
  await choose("密度");
  await expect(view.getByTestId("density-cells")).toHaveCount(1);
  await expect(view.getByTestId("position-marks")).toHaveCount(0);
  await expect(legend).not.toContainText("推定した位置");
  await expect(page.getByTestId("density-key")).toBeVisible();
  await choose("点");
  await expect(view.getByTestId("density-cells")).toHaveCount(0);
  await expect(view.getByTestId("position-marks")).toHaveCount(1);
  await expect(legend).toContainText("観測か推定か不明");
  await expect(page.getByTestId("density-key")).toHaveCount(0);
});

test("without WebGL the landing marks follow the same rule as in 3D", async ({ page }) => {
  await fallback(page, "/dev/viz/trajectories");
  const view = page.getByTestId("trajectory-top-view");
  // Observed in, estimated in, observed out and an observed landing without a call, each with its own mark.
  for (const mark of ["circle-filled", "circle-ring", "square-filled", "diamond-filled"]) {
    expect(await view.locator(`[data-mark="${mark}"]`).count(), mark).toBeGreaterThan(0);
  }
  await expect(page.getByTestId("landing-legend")).toContainText("判定不明");
});

test("without WebGL the contact ghosts switch on and off like in 3D", async ({ page }) => {
  await fallback(page, "/dev/viz/pose");
  const view = page.getByTestId("pose-back-view");
  // At the contact itself the figure stands where the ghost would be; move away from it.
  await page.getByRole("slider").fill("0.3");
  await expect(view.getByTestId("pose-ghost")).toHaveCount(2);
  await page.getByRole("group", { name: "打点の残像" }).getByRole("button", { name: "なし" }).click();
  await expect(view.getByTestId("pose-ghost")).toHaveCount(0);
  await page.getByRole("group", { name: "打点の残像" }).getByRole("button", { name: "打点の残像あり" }).click();
  await expect(view.getByTestId("pose-ghost")).toHaveCount(2);
});

test("without WebGL each compared player keeps a back view of their own", async ({ page }) => {
  await fallback(page, "/dev/viz/pose");
  await page.getByRole("group", { name: "比べる例" }).getByRole("button", { name: "エンドの違う3本" }).click();
  await expect(page.getByTestId("pose-back-view")).toHaveCount(3);
  await page.getByRole("group", { name: "並べ方" }).getByRole("button", { name: "重ねる（腰と向きをそろえる）" }).click();
  await expect(page.getByTestId("pose-back-view")).toHaveCount(1);
  await expect(page.getByTestId("pose-back-view").getByTestId("pose-figure")).toHaveCount(3);
});
