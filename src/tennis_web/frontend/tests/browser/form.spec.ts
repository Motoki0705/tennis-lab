import { expect, test, type Page, type TestInfo } from "@playwright/test";

/**
 * フォームの違い on the match page: rows per stroke, the 3D comparison read
 * only when opened, and the video drawer from the compared miss. demo-003's
 * A2 has a forehand with bands for both groups and other strokes with single
 * misses as dots.
 */
const MATCH = "/matches/demo-003?player=A2";

function collectErrors(page: Page) {
  const errors: string[] = [];
  page.on("console", (m) => {
    if (m.type() === "error") errors.push(m.text());
  });
  page.on("pageerror", (e) => errors.push(String(e)));
  return errors;
}

/** Requests for single shot poses: the comparison's only reads. */
function collectPoseReads(page: Page) {
  const reads: string[] = [];
  page.on("request", (request) => {
    if (/\/api\/matches\/[^/]+\/shot-poses\//.test(new URL(request.url()).pathname)) reads.push(request.url());
  });
  return reads;
}

const section = (page: Page) => page.locator('[data-analysis-section="form"]');
const drawer = (page: Page) => page.getByTestId("point-drawer");

/** Screenshots go to `FORM_SCREENSHOT_DIR` when it is set (the review copy), else to the test's output. */
function shotPath(info: TestInfo, name: string) {
  const dir = process.env.FORM_SCREENSHOT_DIR;
  return dir ? `${dir}/${name}` : info.outputPath(name);
}

const WIDTH = (info: TestInfo) => (info.project.name === "sp" ? 390 : 1440);

test("フォームの違い draws its stroke rows, reads no pose until a dot opens the 3D, and opens that miss in the drawer", async ({ page }, info) => {
  const errors = collectErrors(page);
  const reads = collectPoseReads(page);
  await page.goto(MATCH);
  await expect(page.getByRole("heading", { name: "フォームの違い", exact: true })).toBeVisible();
  await section(page).scrollIntoViewIfNeeded();
  const forehand = section(page).locator('[data-form-row="forehand"]');
  await expect(forehand.locator("[data-form-band]")).toHaveCount(4);
  await expect(forehand.locator("[data-form-reading]")).toHaveText(/^ミスのときは.+傾向$/);
  const dot = section(page).locator('button[data-form-dot]').first();
  await expect(dot).toBeVisible();
  // Nothing of the 3D is on the page or read before it is opened.
  await page.waitForLoadState("networkidle");
  await expect(section(page).getByTestId("viz-frame")).toHaveCount(0);
  expect(reads).toEqual([]);
  await section(page).screenshot({ path: shotPath(info, `form-${WIDTH(info)}.png`) });

  const row = dot.locator("xpath=ancestor::*[@data-form-row]");
  const stroke = await row.getAttribute("data-form-row");
  await dot.click();
  const compare = section(page).getByTestId("form-compare");
  await expect(compare).toBeVisible();
  await expect(section(page).locator(`[data-form-row="${stroke}"]`)).toHaveClass(/ring-2/);
  const frame = compare.getByTestId("viz-frame");
  await expect(frame).toHaveAttribute("data-viz-phase", /^(ready|no_webgl)$/, { timeout: 30_000 });
  expect(reads.length).toBeGreaterThanOrEqual(1);
  expect(reads.every((url) => url.includes("generation="))).toBe(true);
  await expect(compare.getByTestId("pose-time")).toHaveText("打点");
  await expect(compare.getByTestId("contact-mark")).toBeVisible();
  // The player view has no joint names or counts.
  await expect(compare).not.toContainText(/COCO|関節（|\/17/);
  if (info.project.name === "pc") {
    await compare.scrollIntoViewIfNeeded();
    await page.waitForTimeout(500);
    await compare.screenshot({ path: shotPath(info, "form-3d-1440.png") });
  }

  await compare.getByTestId("form-miss-video").click();
  await expect(drawer(page)).toBeVisible();
  await expect(page).toHaveURL(/[?&]point=[^&]+&shot=[^&]+/);
  const url = new URL(page.url());
  await expect(drawer(page).locator(`[data-shot="${url.searchParams.get("shot")}"][aria-pressed="true"]`)).toHaveCount(1);
  expect(errors).toEqual([]);
});

test("a band opens the comparison of that stroke, and the toggle closes it", async ({ page }) => {
  await page.goto(MATCH);
  const forehand = section(page).locator('[data-form-row="forehand"]');
  await forehand.scrollIntoViewIfNeeded();
  await forehand.locator("[data-form-band]").first().click();
  const compare = section(page).getByTestId("form-compare");
  await expect(compare).toContainText("フォア");
  await expect(compare.getByTestId("viz-frame")).toHaveAttribute("data-viz-phase", /^(ready|no_webgl)$/, { timeout: 30_000 });
  await section(page).getByTestId("form-compare-toggle").click();
  await expect(compare).toHaveCount(0);
});
