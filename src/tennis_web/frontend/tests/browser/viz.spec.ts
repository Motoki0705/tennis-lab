import { expect, type Locator, type Page, test } from "@playwright/test";

import { LONE_FRAME_START, LONE_FRAME_WALK, labStep } from "./lab-pose";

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

/** Pixels that differ between two screenshots of the same element, per region (CSS pixels relative to the element). */
async function changedPixels(page: Page, before: Buffer, after: Buffer, regions: { x: number; y: number; w: number; h: number }[], cssWidth: number) {
  return page.evaluate(
    async ({ a, b, regions, cssWidth }) => {
      const decode = async (b64: string) => {
        const bytes = Uint8Array.from(atob(b64), (c) => c.charCodeAt(0));
        const bitmap = await createImageBitmap(new Blob([bytes], { type: "image/png" }));
        const canvas = new OffscreenCanvas(bitmap.width, bitmap.height);
        const ctx = canvas.getContext("2d");
        if (!ctx) throw new Error("no 2D context");
        ctx.drawImage(bitmap, 0, 0);
        return ctx.getImageData(0, 0, bitmap.width, bitmap.height);
      };
      const [ia, ib] = [await decode(a), await decode(b)];
      const scale = ia.width / cssWidth;
      return regions.map((r) => {
        let changed = 0;
        for (let y = Math.ceil(r.y * scale); y < Math.floor((r.y + r.h) * scale); y++)
          for (let x = Math.ceil(r.x * scale); x < Math.floor((r.x + r.w) * scale); x++) {
            const i = (y * ia.width + x) * 4;
            if (Math.abs(ia.data[i] - ib.data[i]) + Math.abs(ia.data[i + 1] - ib.data[i + 1]) + Math.abs(ia.data[i + 2] - ib.data[i + 2]) > 48) changed++;
          }
        return changed;
      });
    },
    { a: before.toString("base64"), b: after.toString("base64"), regions, cssWidth },
  );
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
    const heading = page.getByRole("heading", { name: screen.heading, exact: true });
    await expect(heading).toBeVisible();
    // The app header must not cover the page heading.
    expect(
      await heading.evaluate((el) => {
        const r = el.getBoundingClientRect();
        const hit = document.elementFromPoint(r.left + 4, r.top + r.height / 2);
        return hit !== null && el.contains(hit);
      }),
    ).toBe(true);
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
  // Pieces of one sample (the contact before lost frames) are counted, and the rest of those shots is drawn.
  await expect(coverage).toContainText("線にしない孤立点 1点");
  const legend = page.getByTestId("landing-legend");
  for (const label of ["観測（塗り）", "推定（輪）", "イン", "アウト", "判定不明"]) await expect(legend).toContainText(label);
  // Every shot that is not drawn is counted with its reason.
  await page.getByRole("radiogroup", { name: "本数" }).getByRole("radio", { name: "すべて" }).click();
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
  await page.getByRole("radiogroup", { name: "視点" }).getByRole("radio", { name: "真上" }).click();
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
  await slider.fill(labStep(0.3));
  await expect(page.getByTestId("pose-time")).toHaveText("+0.300 秒");
  expect((await settledShot(host)).equals(before)).toBe(false);
  // The occluded arm of the late swing (COCO17) is counted, not drawn, and the reason is shown as given.
  await slider.fill(labStep(-0.1));
  await expect(page.getByText("15/17関節", { exact: true })).toBeVisible();
  await expect(page.getByText("17/17関節", { exact: true })).toBeVisible();
  await expect(page.getByText("入ったフォア（COCO17）")).toBeVisible();
  await expect(page.getByTestId("pose-quality-notes")).toContainText("2視点に届かず");
  await expect(page.getByTestId("contact-windows")).toBeVisible();
  await expect(page.getByTestId("coverage-note")).toContainText("表示 2本／全 2本");
});

test("pose: players at different places and ends all stay in view, side by side and overlaid", async ({ page }, info) => {
  const errors = collectErrors(page);
  await ready(page, "/dev/viz/pose");
  await page.getByRole("radiogroup", { name: "比べる例" }).getByRole("radio", { name: "エンドの違う3本" }).click();
  await expect(page.getByText("B側で入ったフォア（SMPL 24）")).toBeVisible();
  await expect(page.getByTestId("viz-frame").first()).toHaveAttribute("data-viz-phase", "ready", { timeout: 30_000 });
  const host = page.getByTestId("viz-canvas-host");
  const slider = page.getByRole("slider");
  const hostBox = await host.boundingBox();
  if (!hostBox) throw new Error("no canvas host");
  const cells = await page.getByTestId("pose-panel-labels").locator(":scope > div").all();
  expect(cells).toHaveLength(3);
  const regions = [];
  for (const cell of cells) {
    const b = await cell.boundingBox();
    if (!b) throw new Error("no panel box");
    regions.push({ x: b.x - hostBox.x, y: b.y - hostBox.y, w: b.width, h: b.height });
  }
  // Each panel's own player moves between two times, so every panel changes where its figure is drawn.
  await slider.fill(labStep(-0.4));
  const early = await settledShot(host);
  await slider.fill(labStep(0.2));
  const late = await settledShot(host);
  const changed = await changedPixels(page, early, late, regions, hostBox.width);
  for (const [i, n] of changed.entries()) expect(n, `panel ${i + 1} shows its moving player`).toBeGreaterThan(300);
  await page.screenshot({ path: info.outputPath(`${info.project.name}-viz-pose-across-ends.png`), fullPage: true });

  await page.getByRole("radiogroup", { name: "並べ方" }).getByRole("radio", { name: "重ねる（腰と向きをそろえる）" }).click();
  await expect(page.getByTestId("pose-panel-labels")).toHaveCount(0);
  const whole = [{ x: 0, y: 0, w: hostBox.width, h: hostBox.height }];
  const overlaidLate = await settledShot(host);
  await slider.fill(labStep(-0.4));
  const overlaidEarly = await settledShot(host);
  expect((await changedPixels(page, overlaidEarly, overlaidLate, whole, hostBox.width))[0]).toBeGreaterThan(300);
  expect(errors).toEqual([]);
});

test("pose: arrow keys step frame by frame, and a joint seen in one frame between lost ones is drawn only there", async ({ page }) => {
  const errors = collectErrors(page);
  await ready(page, "/dev/viz/pose");
  await page.getByRole("radiogroup", { name: "比べる例" }).getByRole("radio", { name: "欠測にはさまれた1フレーム" }).click();
  await expect(page.getByTestId("viz-frame").first()).toHaveAttribute("data-viz-phase", "ready", { timeout: 30_000 });
  const slider = page.getByRole("slider");
  const time = page.getByTestId("pose-time");
  await expect(slider).toHaveValue(String(LONE_FRAME_START.frame));
  await expect(time).toHaveText(LONE_FRAME_START.time);
  const host = page.getByTestId("viz-canvas-host");
  const box = await host.boundingBox();
  if (!box) throw new Error("no canvas host");
  const shots = new Map<number, Buffer>();
  await slider.focus();
  for (const step of LONE_FRAME_WALK) {
    await page.keyboard.press("ArrowLeft");
    await expect(slider).toHaveValue(String(step.frame));
    await expect(time).toHaveText(step.time);
    await expect(page.getByText(`${step.joints}/17関節`, { exact: true })).toBeVisible();
    shots.set(step.frame, await settledShot(host));
  }
  const whole = [{ x: 0, y: 0, w: box.width, h: box.height }];
  const diff = async (a: number, b: number) => (await changedPixels(page, shots.get(a)!, shots.get(b)!, whole, box.width))[0];
  // The lost frames on both sides of the lone one draw nothing of the player (and no ball): the same picture.
  expect(await diff(34, 32)).toBe(0);
  // The lone frame adds the wrist's dot only: a few pixels, against a whole figure in the next frame.
  const dot = await diff(34, 33);
  const figure = await diff(34, 35);
  expect(dot).toBeGreaterThan(0);
  expect(dot * 20, `dot ${dot} px, figure ${figure} px`).toBeLessThan(figure);
  expect(errors).toEqual([]);
});

test("serve: both displays draw at most the chosen limit and count the rest", async ({ page }) => {
  await ready(page, "/dev/viz/serve");
  await page.getByRole("radiogroup", { name: "描く上限" }).getByRole("radio", { name: "10本" }).click();
  for (const display of ["4つに並べる", "重ねる"]) {
    await page.getByRole("radiogroup", { name: "並べ方" }).getByRole("radio", { name: display, exact: true }).click();
    await expect(page.getByTestId("viz-frame").first()).toHaveAttribute("data-viz-phase", "ready", { timeout: 30_000 });
    const coverage = page.getByTestId("coverage-note");
    await expect(coverage).toContainText("表示 10本／全");
    await expect(coverage).toContainText("表示の上限を超えた");
  }
  await page.getByRole("radiogroup", { name: "描く上限" }).getByRole("radio", { name: /既定/ }).click();
  await expect(page.getByTestId("coverage-note")).not.toContainText("表示の上限を超えた");
});

test("serve: four labelled panels, and an overlay with the unresolved group", async ({ page }) => {
  await ready(page, "/dev/viz/serve");
  const labels = page.getByTestId("serve-grid-labels");
  for (const text of ["デュース・得点", "デュース・失点", "アド・得点", "アド・失点"]) await expect(labels).toContainText(text);
  await page.getByRole("radiogroup", { name: "並べ方" }).getByRole("radio", { name: "重ねる" }).click();
  await expect(page.getByTestId("serve-grid-labels")).toHaveCount(0);
  await expect(page.getByText("勝敗が未確定")).toBeVisible();
  await expect(page.getByRole("radiogroup", { name: "サイド" })).toBeVisible();
});

test("positions: the legend follows the display, and the missing count is the shown phase's", async ({ page }) => {
  await ready(page, "/dev/viz/positions");
  await expect(page.getByTestId("position-panel-labels")).toBeVisible();
  const legend = page.getByTestId("position-legend");
  for (const label of ["観測した位置", "推定した位置", "観測か推定か不明"]) await expect(legend).toContainText(label);
  await expect(page.getByTestId("density-key")).toBeVisible();
  await page.getByRole("radiogroup", { name: "表示" }).getByRole("radio", { name: "密度", exact: true }).click();
  await expect(legend).not.toContainText("推定した位置");
  await expect(page.getByTestId("density-key")).toBeVisible();
  await page.getByRole("radiogroup", { name: "表示" }).getByRole("radio", { name: "点", exact: true }).click();
  await expect(legend).toContainText("観測か推定か不明");
  await expect(page.getByTestId("density-key")).toHaveCount(0);

  // Every phase has the same players in the same points, so drawn + not drawn must add up to the same total.
  const totals = new Set<string>();
  const missing: number[] = [];
  for (const phase of ["サーブの打点", "レシーブの打点", "ポイントの終わり"]) {
    await page.getByRole("radiogroup", { name: "局面" }).getByRole("radio", { name: phase }).click();
    const text = (await page.getByTestId("coverage-note").textContent()) ?? "";
    totals.add(/全 (\d+)点/.exec(text)?.[1] ?? "none");
    missing.push(Number(/描けない (\d+)点/.exec(text)?.[1] ?? "0"));
  }
  expect([...totals]).toHaveLength(1);
  expect(new Set(missing).size).toBeGreaterThan(1);
});

test("the benchmark leaves out the time the canvas was off screen, and says so", async ({ page }) => {
  test.setTimeout(60_000);
  const frame = await ready(page, "/dev/viz/positions");
  // Room below the page so the canvas can leave the screen.
  await page.evaluate(() => {
    const spacer = document.createElement("div");
    spacer.style.height = "4000px";
    document.body.append(spacer);
  });
  await page.getByRole("button", { name: "4秒回して計測" }).click();
  await page.waitForTimeout(500);
  await page.evaluate(() => window.scrollTo(0, document.body.scrollHeight));
  await page.waitForTimeout(5_000);
  await expect(frame).not.toHaveAttribute("data-bench", /fps/);
  await frame.scrollIntoViewIfNeeded();
  await expect(frame).toHaveAttribute("data-bench", /fps/, { timeout: 30_000 });
  const bench = JSON.parse((await frame.getAttribute("data-bench")) ?? "null") as { frames: number; fps: number; maxMs: number; pauses: number };
  expect(bench.pauses).toBeGreaterThanOrEqual(1);
  expect(bench.maxMs).toBeLessThan(2_000);
  expect(bench.fps).toBeGreaterThan(2);
  await expect(page.getByTestId("viz-perf")).toContainText("描画が止まった");
});

test("the benchmark counts only the frames after its start, even after the page sat idle", async ({ page }) => {
  test.setTimeout(60_000);
  const frame = await ready(page, "/dev/viz/positions");
  // Drawing is on demand: nothing is drawn while the page is idle.
  await page.waitForTimeout(5_000);
  await page.getByRole("button", { name: "4秒回して計測" }).click();
  await expect(frame).toHaveAttribute("data-bench", /fps/, { timeout: 30_000 });
  const bench = JSON.parse((await frame.getAttribute("data-bench")) ?? "null") as { frames: number; fps: number };
  expect(bench.frames).toBeGreaterThan(1);
  expect(bench.fps).toBeGreaterThan(0);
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

test("3D controls use the shared Segmented radiogroup with arrow/Home/End keyboard navigation", async ({ page }) => {
  await ready(page, "/dev/viz/trajectories");
  const views = page.getByRole("radiogroup", { name: "視点" });
  const radios = views.getByRole("radio");
  const count = await radios.count();
  expect(count).toBeGreaterThanOrEqual(4);
  const checked = views.locator('[role="radio"][aria-checked="true"]');
  await expect(checked).toHaveCount(1);
  await checked.focus();
  await expect(checked).toBeFocused();

  await page.keyboard.press("ArrowRight");
  const second = radios.nth(1);
  await expect(second).toHaveAttribute("aria-checked", "true");
  await expect(second).toBeFocused();

  await page.keyboard.press("End");
  const last = radios.nth(count - 1);
  await expect(last).toHaveAttribute("aria-checked", "true");
  await expect(last).toBeFocused();

  await page.keyboard.press("Home");
  const first = radios.nth(0);
  await expect(first).toHaveAttribute("aria-checked", "true");
  await expect(first).toBeFocused();

  // Only the checked radio is in the tab order, so Tab leaves the group in one step.
  await page.keyboard.press("Tab");
  const inside = await views.evaluate((el) => el.contains(document.activeElement));
  expect(inside).toBe(false);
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
