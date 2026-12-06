import { expect, test } from "@playwright/test";

/** A short recording of the trajectory part (test-results/, the CI artifact). */
test.use({ video: { mode: "on", size: { width: 1440, height: 900 } } });
// Decided before the page fixture starts, so the phone project records nothing.
test.skip(({ isMobile }) => isMobile, "one recording is enough");

test("a short walkthrough of the trajectory part", async ({ page }) => {
  await page.goto("/dev/viz/trajectories");
  await expect(page.getByTestId("viz-frame").first()).toHaveAttribute("data-viz-phase", "ready", { timeout: 30_000 });
  const host = page.getByTestId("viz-canvas-host");
  await host.scrollIntoViewIfNeeded();
  const box = await host.boundingBox();
  if (!box) throw new Error("no canvas host");
  // Orbit by dragging, then the presets, then one shot emphasised.
  await page.mouse.move(box.x + box.width * 0.7, box.y + box.height * 0.4);
  await page.mouse.down();
  await page.mouse.move(box.x + box.width * 0.4, box.y + box.height * 0.45, { steps: 30 });
  await page.mouse.up();
  await page.waitForTimeout(500);
  for (const preset of ["真上", "横", "A側の後ろ"]) {
    await page.getByRole("radiogroup", { name: "視点" }).getByRole("radio", { name: preset }).click();
    await page.waitForTimeout(1200);
  }
  await page.getByRole("button", { name: "一覧の先頭から順に見る" }).click();
  await expect(page.getByTestId("selection-card")).toBeVisible();
  await page.waitForTimeout(800);
  await page.getByTestId("selection-card").getByRole("button", { name: "次へ" }).click();
  await page.waitForTimeout(1200);
});
