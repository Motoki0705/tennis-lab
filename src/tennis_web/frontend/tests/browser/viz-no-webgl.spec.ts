import { expect, type Page, test } from "@playwright/test";

import { LONE_FRAME_START, LONE_FRAME_WALK, labStep } from "./lab-pose";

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
  // Click a landing mark inside a trajectory group (the group's bbox centre sits in empty space off the thin polyline).
  await view.locator("g.cursor-pointer [data-mark]").last().click();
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
  await page.getByRole("slider").fill(labStep(0.3));
  await expect(page.getByTestId("pose-time")).toHaveText("+0.300 秒");
});

test("without WebGL the position display switches between points and density", async ({ page }) => {
  await fallback(page, "/dev/viz/positions");
  const view = page.getByTestId("position-top-view").first();
  const legend = page.getByTestId("position-legend");
  const choose = (name: string) => page.getByRole("radiogroup", { name: "表示" }).getByRole("radio", { name, exact: true }).click();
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

test("without WebGL the positioning tab can select an actual court mark and open its point", async ({ page }) => {
  await fallback(page, "/matches/demo-001/positions");
  const views = page.getByTestId("position-top-view");
  await expect(views).toHaveCount(2);
  await expect(views.first().getByRole("img", { name: /得点したポイント/ })).toBeVisible();
  await expect(views.last().getByRole("img", { name: /失点したポイント/ })).toBeVisible();
  await expect(page.getByTestId("viz-fallback").locator("figcaption")).toHaveText(["得点したポイント", "失点したポイント"]);
  await expect(page.getByTestId("coverage-note")).toBeHidden();
  const display = page.getByRole("radiogroup", { name: "表示" });
  await display.getByRole("radio", { name: "密度", exact: true }).click();
  await expect(page.getByTestId("density-cells")).toHaveCount(2);
  await expect(page.getByTestId("position-marks")).toHaveCount(0);
  await display.getByRole("radio", { name: "点", exact: true }).click();
  await views.first().getByTestId("position-marks").locator(":scope > circle").last().click();
  const card = page.getByTestId("selection-card");
  await expect(card).toBeVisible();
  const point = /第(\d+)ポイント/.exec(await card.innerText())?.[1];
  expect(point).toBeTruthy();
  await card.getByRole("button", { name: "このポイントを開く" }).click();
  await expect(page).toHaveURL(`/matches/demo-001/points?point=demo-001-p${point}`);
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
  await page.getByRole("slider").fill(labStep(0.3));
  await expect(view.getByTestId("pose-ghost")).toHaveCount(2);
  await page.getByRole("radiogroup", { name: "打点の残像" }).getByRole("radio", { name: "なし" }).click();
  await expect(view.getByTestId("pose-ghost")).toHaveCount(0);
  await page.getByRole("radiogroup", { name: "打点の残像" }).getByRole("radio", { name: "打点の残像あり" }).click();
  await expect(view.getByTestId("pose-ghost")).toHaveCount(2);
});

test("without WebGL arrow keys step frame by frame, and a joint seen in one frame between lost ones is a dot only there", async ({ page }) => {
  await fallback(page, "/dev/viz/pose");
  await page.getByRole("radiogroup", { name: "比べる例" }).getByRole("radio", { name: "欠測にはさまれた1フレーム" }).click();
  const slider = page.getByRole("slider");
  const time = page.getByTestId("pose-time");
  const figure = page.getByTestId("pose-back-view").getByTestId("pose-figure");
  await expect(slider).toHaveValue(String(LONE_FRAME_START.frame));
  await expect(time).toHaveText(LONE_FRAME_START.time);
  await slider.focus();
  for (const step of LONE_FRAME_WALK) {
    await page.keyboard.press("ArrowLeft");
    await expect(slider).toHaveValue(String(step.frame));
    await expect(time).toHaveText(step.time);
    await expect(page.getByText(`${step.joints}/17関節`, { exact: true })).toBeVisible();
    if (step.joints === 0) {
      // A lost frame: no figure (no dot, no bone), and the view says so; the contact's ghost stays.
      await expect(figure).toHaveCount(0);
      await expect(page.getByTestId("pose-missing-now")).toBeVisible();
      await expect(page.getByTestId("pose-ghost")).toHaveCount(1);
    } else if (step.joints === 1) {
      // The lone wrist: one dot, no bone (its neighbours are missing), no head.
      await expect(figure.locator("[data-joint]")).toHaveCount(1);
      await expect(figure.locator("line")).toHaveCount(0);
      await expect(figure.locator("circle")).toHaveCount(1);
    } else {
      await expect(figure.locator("line")).not.toHaveCount(0);
      await expect(page.getByTestId("pose-missing-now")).toHaveCount(0);
    }
  }
  // Playback moves on from frame to frame (the slider's value is always a frame) and stops on request.
  const before = Number(await slider.inputValue());
  await page.getByRole("button", { name: "再生" }).click();
  await expect.poll(async () => Number(await slider.inputValue())).toBeGreaterThan(before);
  await page.getByRole("button", { name: "止める" }).click();
  const stopped = await slider.inputValue();
  await expect(time).toHaveText(/^[+-]\d\.\d{3} 秒$/);
  await page.waitForTimeout(300);
  expect(await slider.inputValue()).toBe(stopped);
});

test("without WebGL each compared player keeps a back view of their own", async ({ page }) => {
  await fallback(page, "/dev/viz/pose");
  await page.getByRole("radiogroup", { name: "比べる例" }).getByRole("radio", { name: "エンドの違う3本" }).click();
  await expect(page.getByTestId("pose-back-view")).toHaveCount(3);
  await page.getByRole("radiogroup", { name: "並べ方" }).getByRole("radio", { name: "重ねる（腰と向きをそろえる）" }).click();
  await expect(page.getByTestId("pose-back-view")).toHaveCount(1);
  await expect(page.getByTestId("pose-back-view").getByTestId("pose-figure")).toHaveCount(3);
});

test("serve analysis keyboard filters and selection work in 2D and open the selected serve's point", async ({ page }, info) => {
  const match = "/matches/demo-001";
  const frame = await fallback(page, `${match}/serve`);
  await expect(frame.getByTestId("trajectory-top-view")).toHaveCount(4);
  for (const label of ["デュース・得点", "デュース・失点", "アド・得点", "アド・失点"]) await expect(frame.locator("figcaption", { hasText: label })).toBeVisible();

  const list = page.getByText(/^サーブ一覧（\d+本）$/);
  await list.press("Enter");
  const missing = page.getByRole("listitem").filter({ hasText: /軌道なし（/ }).first();
  const missingPoint = (await missing.innerText()).match(/^ポイント (\d+)/)?.[1];
  expect(missingPoint).toBeDefined();
  await expect(missing.getByRole("link")).toHaveAttribute("href", `${match}/points?point=demo-001-p${missingPoint}`);
  await list.press("Enter");

  const pairs = page.getByRole("radiogroup", { name: "サーブしたペア" });
  await pairs.getByRole("radio", { name: "デモペアA" }).press("ArrowRight");
  const pairB = pairs.getByRole("radio", { name: "デモペアB" });
  await expect(pairB).toBeFocused();
  await expect(pairB).toHaveAttribute("aria-checked", "true");
  await expect(frame).toHaveAttribute("aria-label", "デモペアBのサーブの軌道");

  const layout = page.getByRole("radiogroup", { name: "並べ方" });
  await layout.getByRole("radio", { name: "4つに並べる" }).press("ArrowRight");
  await expect(layout.getByRole("radio", { name: "重ねる" })).toBeFocused();
  await expect(frame.getByTestId("trajectory-top-view")).toHaveCount(1);
  const number = page.getByRole("radiogroup", { name: "サーブ", exact: true });
  await number.getByRole("radio", { name: "すべて" }).press("End");
  const second = number.getByRole("radio", { name: "第2" });
  await expect(second).toBeFocused();
  await expect(second).toHaveAttribute("aria-checked", "true");
  await expect(page.getByTestId("coverage-note")).toContainText("絞り込みで非表示");

  await page.getByRole("button", { name: "最初の軌道を選ぶ" }).press("Enter");
  const card = page.getByTestId("selection-card");
  const selected = card.getByText(/^ポイント \d+ · 第2サーブ/);
  await expect(selected).toBeVisible();
  const numberOfPoint = (await selected.innerText()).match(/^ポイント (\d+)/)?.[1];
  expect(numberOfPoint).toBeDefined();
  await page.screenshot({ path: info.outputPath(`${info.project.name}-serve-2d.png`), fullPage: true });
  await card.getByRole("button", { name: "このポイントを開く" }).press("Enter");
  await expect(page).toHaveURL(`${match}/points?point=demo-001-p${numberOfPoint}`);
  await expect(page.getByRole("heading", { name: `ポイント ${numberOfPoint}`, exact: true })).toBeVisible();
});
