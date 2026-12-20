import { expect, test, type Page } from "@playwright/test";

/** Without WebGL the form comparison falls back to the pose view's 2D back view and says why. */
test.use({ launchOptions: { args: ["--disable-webgl", "--disable-3d-apis"] } });

function collectErrors(page: Page) {
  const errors: string[] = [];
  page.on("console", (m) => {
    if (m.type() === "error") errors.push(m.text());
  });
  page.on("pageerror", (e) => errors.push(String(e)));
  return errors;
}

test("the form comparison shows the 2D back view and says why", async ({ page }) => {
  const errors = collectErrors(page);
  await page.goto("/matches/demo-003?player=A2");
  const section = page.locator('[data-analysis-section="form"]');
  await section.scrollIntoViewIfNeeded();
  await section.getByTestId("form-compare-toggle").click();
  const compare = section.getByTestId("form-compare");
  await expect(compare.getByTestId("viz-frame")).toHaveAttribute("data-viz-phase", "no_webgl", { timeout: 30_000 });
  await expect(compare.getByTestId("viz-fallback")).toBeVisible();
  await expect(compare.getByTestId("pose-back-view")).toBeVisible();
  await expect(compare.locator("canvas")).toHaveCount(0);
  expect(errors).toEqual([]);
});
