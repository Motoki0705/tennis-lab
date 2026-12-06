import { expect, test } from "@playwright/test";

const match = "/matches/demo-001";
const labels = ["デュース・得点", "デュース・失点", "アド・得点", "アド・失点"];

test("serve analysis opens from both navigations and compares the same four groups in 3D", async ({ page, isMobile }, info) => {
  await page.goto(match);
  const tabs = page.getByRole("navigation", { name: "試合の表示切り替え" });
  const serveTab = tabs.getByRole("link", { name: "サーブ分析" });
  await serveTab.click();
  await expect(serveTab).toHaveAttribute("aria-current", "page");
  const stats = page.getByRole("region", { name: "サイドと得失点で比べる" });
  for (const label of labels) {
    const card = stats.getByRole("article").filter({ has: page.getByRole("heading", { name: label }) });
    await expect(card.getByText("平均球速", { exact: false }).first()).toBeVisible();
    await expect(card.getByText(/^第1 \d+本$/)).toBeVisible();
    await expect(card.getByText(/^第2 \d+本$/)).toBeVisible();
  }
  const breakdown = stats.getByText("コース・打ち方・根拠").first();
  await breakdown.click();
  await expect(stats.getByText("ワイド", { exact: true }).first()).toBeVisible();
  await expect(stats.getByText("オーバーハンドサーブ", { exact: true }).first()).toBeVisible();
  await breakdown.click();

  const frame = page.getByTestId("viz-frame");
  const expectReady = async () => {
    await frame.scrollIntoViewIfNeeded();
    await expect(frame).toHaveAttribute("data-viz-phase", "ready", { timeout: 30_000 });
    await expect(frame).toHaveAttribute("data-draw-calls", /^[1-9]\d*$/);
  };
  await expectReady();
  await tabs.getByRole("link", { name: "まとめ" }).click();
  await expect(page).toHaveURL(match);
  if (isMobile) await page.getByRole("button", { name: "メニューを開く" }).click();
  const sidebar = page.getByRole("navigation", { name: "サイドバー" });
  await sidebar.getByRole("link", { name: "サーブ分析" }).click();
  await expect(page).toHaveURL(`${match}/serve`);
  if (isMobile) await expect(page.getByRole("dialog", { name: "メニュー" })).toHaveCount(0);
  const visibleTab = () => serveTab.evaluate((link) => {
    const row = link.closest("nav")!.getBoundingClientRect();
    const tab = link.getBoundingClientRect();
    return tab.left >= row.left - 1 && tab.right <= row.right + 1;
  });
  await expect.poll(visibleTab).toBe(true);

  await expectReady();
  await expect(frame.locator("canvas")).toBeVisible();
  const grid = frame.getByTestId("serve-grid-labels");
  for (const label of labels) await expect(grid.getByText(new RegExp(label))).toBeVisible();
  await page.evaluate(() => window.scrollTo(0, 0));
  await page.screenshot({ path: info.outputPath(`${info.project.name}-serve.png`), fullPage: true });
  await page.getByRole("radiogroup", { name: "並べ方" }).getByRole("radio", { name: "重ねる" }).click();
  await expect(grid).toHaveCount(0);
  await expect(frame.locator("canvas")).toBeVisible();
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBe(info.project.use.viewport?.width);
});
