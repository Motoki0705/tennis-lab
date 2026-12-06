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
    await expect(card.getByText("平均球速", { exact: true }).first()).toBeVisible();
    await expect(card.getByText(/^\d+ km\/h$/)).toBeVisible();
    await expect(card.getByText(/^第[12] \d+本$/).filter({ visible: true })).toHaveCount(0);
    await expect(card.getByText(/参考|範囲推定|番号不明/).filter({ visible: true })).toHaveCount(0);
  }
  const deuceWon = stats.getByRole("article").filter({ has: page.getByRole("heading", { name: "デュース・得点" }) });
  const breakdown = deuceWon.getByText("コース・打ち方・根拠");
  await breakdown.click();
  await expect(deuceWon.getByText("第1 3本")).toBeVisible();
  await expect(deuceWon.getByText("第2 1本")).toBeVisible();
  const speedDetails = deuceWon.getByRole("definition").first();
  await expect(speedDetails).toBeVisible();
  await expect(speedDetails).toContainText(/^\d+km\/h（参考）/);
  await expect(deuceWon.getByText("ワイド", { exact: true })).toBeVisible();
  await expect(deuceWon.getByText("オーバーハンドサーブ", { exact: true })).toBeVisible();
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

  // Pair B's point 19 was lost from the ad court; its wide serve has a course but no trajectory.
  await page.getByRole("radiogroup", { name: "サーブしたペア" }).getByRole("radio", { name: "デモペアB" }).click();
  const adLost = stats.getByRole("article").filter({ has: page.getByRole("heading", { name: "アド・失点" }) });
  await adLost.getByText("コース・打ち方・根拠").press("Enter");
  const speedSources = adLost.getByText("平均球速に含まれるサーブ");
  await speedSources.press("Enter");
  await expect(adLost.getByRole("link")).toHaveCount(2);
  await expect(adLost.getByRole("link", { name: /^ポイント 10 · 第1サーブ/ })).toBeVisible();
  await expect(adLost.getByRole("link", { name: /^ポイント 39 · 第2サーブ/ })).toBeVisible();
  await speedSources.press("Enter");
  const wideSources = page.getByText("ワイドのサーブ", { exact: true });
  const wideDetails = adLost.getByRole("definition").filter({ has: wideSources });
  await expect(wideDetails).toContainText("5本中 2本");
  await expect(wideDetails).toContainText("厳格な集計 4本中 1本");
  await expect(wideDetails).toContainText("推定した着地点から判定 1本");
  await wideDetails.getByText("ワイドのサーブ", { exact: true }).press("Enter");
  await expect(wideDetails.getByRole("link")).toHaveCount(2);
  await expect(wideDetails.getByRole("link", { name: /^ポイント 10 · 第2サーブ · 結果不明/ })).toBeVisible();
  const linkName = /^ポイント 19 · 第1サーブ/;
  const wideServe = adLost.getByRole("listitem").filter({ has: page.getByRole("link", { name: linkName }) });
  await expect(wideServe.getByText(/ワイド ・ 軌道なし（打った直後の球速を測れなかった）/)).toBeVisible();
  const pointLink = wideServe.getByRole("link", { name: linkName });
  await expect(pointLink).toHaveAttribute("href", `${match}/points?point=demo-001-p19`);
  await pointLink.press("Enter");
  await expect(page).toHaveURL(`${match}/points?point=demo-001-p19`);
  await expect(page.getByRole("heading", { name: "ポイント 19", exact: true })).toBeVisible();
});
