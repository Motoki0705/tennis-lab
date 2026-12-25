import { expect, test } from "@playwright/test";

import { chips, collectErrors, drawer, expectScene, jump, openAsFirstPlayer, stage, untidyWords } from "./match-page";

/** Without WebGL the stage draws the same scenes from above and as line figures, says why, and its shots can still be opened. */
test.use({ launchOptions: { args: ["--disable-webgl", "--disable-3d-apis"] } });

test("sections, a point and a form are drawn in 2D from the same shots", async ({ page }, info) => {
  const errors = collectErrors(page);
  const player = await openAsFirstPlayer(page, "demo-003");
  await expect(stage(page)).toHaveAttribute("data-stage-phase", "no-webgl");
  await expect(stage(page).getByRole("status").first()).toHaveText("3Dを表示できないブラウザーのため、図で示します。");
  await expect(page.locator("canvas")).toHaveCount(0);

  await jump(page, "サーブ");
  await expectScene(page, `serve:${player}:all`);
  const all = await stage(page).locator("[data-flat-shot]").count();
  const deuce = page.locator('[data-serve-side="deuce"]');
  await deuce.click();
  await expectScene(page, `serve:${player}:deuce`);
  const shots = stage(page).locator("[data-flat-shot]");
  expect(await shots.count()).toBeLessThan(all);
  await page.screenshot({ path: info.outputPath(`${info.project.name}-flat-serve.png`) });

  // A path opens its point, which is drawn as a whole with the chosen shot in front.
  await shots.first().locator("path").last().click({ force: true });
  await expectScene(page, /^point:/);
  const chosen = new URL(page.url()).searchParams.get("shot")!;
  await expect(drawer(page).locator(`[data-shot="${chosen}"]`)).toHaveAttribute("aria-current", "true");
  await expect(stage(page).locator(`[data-flat-shot="${chosen}"]`)).toHaveAttribute("opacity", "1");
  expect(await stage(page).locator('[data-flat-shot][opacity="0.25"]').count()).toBeGreaterThan(0);
  await stage(page).getByRole("button", { name: "ポイントを閉じる" }).click();

  await jump(page, "フォーム");
  await expect(stage(page).locator("[data-flat-figure]")).toHaveCount(2);
  const lane = page.locator('#section-form [data-form-measure]').filter({ has: page.locator('[aria-pressed="true"]') }).locator('[data-lane="a"]');
  await expect(stage(page)).toContainText((await lane.getAttribute("aria-valuetext"))!.split("（")[0]);
  await page.screenshot({ path: info.outputPath(`${info.project.name}-flat-form.png`) });
  expect(errors).toEqual([]);
});

test("no words on the drawings cover each other or go over the edge of the stage", async ({ page }) => {
  await openAsFirstPlayer(page, "demo-003");
  const found: string[] = [];
  for (const chip of ["ショット", "配置", "サーブ", "配球"]) {
    await jump(page, chip);
    found.push(...(await untidyWords(page, "zone")).map((words) => `${chip}: ${words}`));
  }
  expect(found).toEqual([]);
});

test("a pressed chip holds its section and the stage while the page glides past others", async ({ page }) => {
  await openAsFirstPlayer(page);
  // Every section the chips have been on since, in order. Without the 3D the CPU has time for each step of the way.
  await chips(page).evaluate((nav) => {
    const passed: (string | null)[] = [];
    Object.assign(window, { passed });
    new MutationObserver(() => {
      const on = nav.querySelector('[aria-current="true"]')?.textContent ?? null;
      if (passed.at(-1) !== on) passed.push(on);
    }).observe(nav, { subtree: true, attributeFilter: ["aria-current"] });
  });
  // The last section is too short to reach the top.
  const way = [["映像", /^opening:/], ["失点", /^losses:/], ["配球", /^placement:/], ["数値", /^key-numbers:/]] as const;
  for (const [chip, scene] of way) {
    await chips(page).getByRole("button", { name: chip, exact: true }).click();
    let before = -1;
    await expect.poll(async () => {
      const at = await page.evaluate(() => window.scrollY);
      const still = at === before;
      before = at;
      return still;
    }, { intervals: [400] }).toBe(true);
    await expectScene(page, scene);
  }
  expect(await page.evaluate(() => (window as unknown as { passed: string[] }).passed)).toEqual(way.map(([chip]) => chip));
});
