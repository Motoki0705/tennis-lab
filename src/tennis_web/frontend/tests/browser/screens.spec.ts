import { expect, test, type Page } from "@playwright/test";

const SCREENS = [
  { name: "list", path: "/matches", heading: "試合を選んでください" },
  { name: "summary", path: "/matches/demo-001", heading: "この試合から見えたこと" },
  { name: "court", path: "/matches/demo-001/court", heading: "コートで見る配球" },
  { name: "points", path: "/matches/demo-001/points?point=demo-001-p5", heading: "ポイントを1つずつ見る" },
];

function collectErrors(page: Page) {
  const errors: string[] = [];
  page.on("console", (m) => {
    if (m.type() === "error") errors.push(m.text());
  });
  page.on("pageerror", (e) => errors.push(String(e)));
  return errors;
}

const sidebar = (page: Page) => page.getByRole("navigation", { name: "サイドバー" });
const sheet = (page: Page) => page.getByRole("dialog", { name: "メニュー" });
/** The dimmed area beside the sheet. It has no role, so it is found by its slot. */
const sheetOverlay = (page: Page) => page.locator('[data-slot="sheet-overlay"]');
const matchLink = (page: Page, title: string) => sidebar(page).getByRole("link", { name: new RegExp(`^${title}`) });
const tab = (page: Page, label: string) =>
  page.getByRole("navigation", { name: "試合の表示切り替え" }).getByRole("link", { name: label, exact: true });

/**
 * Waits until the sheet and its overlay have finished their opening animation,
 * as a person sees the sheet before pressing anything. Radix starts listening
 * for presses outside the sheet in a timer after the sheet appears; on CI a
 * press sent as soon as the sheet was visible arrived before that and was
 * ignored, leaving the sheet open (#3648).
 */
async function expectSheetOpened(page: Page) {
  await expect(sheet(page)).toBeVisible();
  for (const part of [sheet(page), sheetOverlay(page)]) {
    await part.evaluate(async (element) => {
      await Promise.all(element.getAnimations().map((animation) => animation.finished));
    });
  }
}

/** On a phone the sidebar is a sheet behind the menu button; at 1440px it is always shown. */
async function openSidebar(page: Page, isMobile: boolean) {
  if (!isMobile) return;
  await expect(sheet(page)).toHaveCount(0);
  await page.getByRole("button", { name: "メニューを開く" }).click();
  await expectSheetOpened(page);
}

async function closeSidebar(page: Page, isMobile: boolean) {
  if (!isMobile) return;
  await page.getByRole("button", { name: "メニューを閉じる" }).click();
  await expect(sheet(page)).toHaveCount(0);
}

async function chooseMatch(page: Page, isMobile: boolean, title: string) {
  await openSidebar(page, isMobile);
  await matchLink(page, title).click();
  // Choosing a match closes the sheet.
  await expect(sheet(page)).toHaveCount(0);
}

async function expectSelected(page: Page, isMobile: boolean, title: string, segment: "" | "court" | "points") {
  const label = { "": "まとめ", court: "コート分析", points: "ポイントと映像" }[segment];
  await expect(tab(page, label)).toHaveAttribute("aria-current", "page");
  await openSidebar(page, isMobile);
  await expect(matchLink(page, title)).toHaveAttribute("aria-current", segment === "" ? "page" : "true");
  await expect(sidebar(page).locator("a[aria-current]")).toHaveCount(1);
  await closeSidebar(page, isMobile);
}

for (const screen of SCREENS) {
  test(`${screen.name} renders without console errors`, async ({ page }, info) => {
    const errors = collectErrors(page);
    await page.goto(screen.path);
    await expect(page.getByRole("heading", { name: screen.heading })).toBeVisible();
    await expect(page.getByText("デモ用の架空データ").or(page.getByText("デモデータ")).first()).toBeVisible();
    await page.waitForLoadState("networkidle");
    await page.screenshot({ path: info.outputPath(`${info.project.name}-${screen.name}.png`), fullPage: true });
    expect(errors).toEqual([]);
  });
}

test("the sidebar starts with the new match entry and lists matches newest first", async ({ page, isMobile }, info) => {
  const errors = collectErrors(page);
  await page.goto("/matches");
  await expect(page.getByRole("heading", { name: "試合を選んでください" })).toBeVisible();
  if (isMobile) {
    await expect(sidebar(page)).toBeHidden();
    await page.screenshot({ path: info.outputPath(`${info.project.name}-sidebar-closed.png`), animations: "disabled" });
    await page.getByRole("button", { name: "試合一覧を開く" }).click();
    await expect(sheet(page)).toBeVisible();
  }
  const newMatch = page.getByRole("button", { name: /新しい試合/ });
  await expect(newMatch).toBeDisabled();
  await expect(newMatch).toContainText("準備中");
  // No feature is implemented yet, so the section is not shown at all.
  await expect(page.getByRole("region", { name: "機能" })).toHaveCount(0);
  await expect(sidebar(page).getByRole("heading", { name: "2026年11月" })).toBeVisible();
  await expect(sidebar(page).getByRole("link")).toHaveText([/^秋季リーグ 第3戦/, /^練習試合/, /^新人戦 2回戦/]);
  await expect(sidebar(page).locator("a[aria-current]")).toHaveCount(0);
  await expect(page.getByText("ログインなしのデモ表示").filter({ visible: true })).toBeVisible();
  await page.screenshot({ path: info.outputPath(`${info.project.name}-sidebar-open.png`), animations: "disabled" });
  expect(errors).toEqual([]);
});

test("choosing matches and tabs keeps the sidebar selection, also through back and forward", async ({ page, isMobile }, info) => {
  const errors = collectErrors(page);
  await page.goto("/matches");
  await chooseMatch(page, isMobile, "練習試合");
  await expect(page).toHaveURL(/\/matches\/demo-002$/);
  await expect(page.getByRole("heading", { name: "この試合から見えたこと" })).toBeVisible();
  await expect(page.getByRole("main").getByText("練習試合", { exact: true })).toBeVisible();
  await expectSelected(page, isMobile, "練習試合", "");

  await tab(page, "コート分析").click();
  await expect(page).toHaveURL(/\/matches\/demo-002\/court$/);
  await expectSelected(page, isMobile, "練習試合", "court");

  await chooseMatch(page, isMobile, "新人戦 2回戦");
  await expect(page).toHaveURL(/\/matches\/demo-003$/);
  await expectSelected(page, isMobile, "新人戦 2回戦", "");
  await page.screenshot({ path: info.outputPath(`${info.project.name}-switched.png`) });

  await page.goBack();
  await expect(page).toHaveURL(/\/matches\/demo-002\/court$/);
  await expect(page.getByRole("heading", { name: "コートで見る配球" })).toBeVisible();
  await expectSelected(page, isMobile, "練習試合", "court");
  await page.goBack();
  await expect(page).toHaveURL(/\/matches\/demo-002$/);
  await expectSelected(page, isMobile, "練習試合", "");
  await page.goForward();
  await expect(page).toHaveURL(/\/matches\/demo-002\/court$/);
  await page.goForward();
  await expect(page).toHaveURL(/\/matches\/demo-003$/);
  await expectSelected(page, isMobile, "新人戦 2回戦", "");
  await page.goBack();
  await page.goBack();
  await expect(page).toHaveURL(/\/matches\/demo-002$/);
  await page.goBack();
  await expect(page).toHaveURL(/\/matches$/);
  await expect(page.getByRole("heading", { name: "試合を選んでください" })).toBeVisible();
  await openSidebar(page, isMobile);
  await expect(sidebar(page).locator("a[aria-current]")).toHaveCount(0);
  expect(errors).toEqual([]);
});

test("a direct link opens the match tab with the sidebar selection", async ({ page, isMobile }) => {
  await page.goto("/matches/demo-003/points?point=demo-003-p2");
  await expect(page.getByRole("heading", { name: "ポイントを1つずつ見る" })).toBeVisible();
  await expectSelected(page, isMobile, "新人戦 2回戦", "points");
  await page.reload();
  await expectSelected(page, isMobile, "新人戦 2回戦", "points");
});

test("an unknown match keeps the sidebar to choose another", async ({ page, isMobile }) => {
  // The status can be 200 once streaming has started; the page itself says the match is missing.
  await page.goto("/matches/demo-999");
  await expect(page.getByRole("heading", { name: "試合が見つかりません" })).toBeVisible();
  await chooseMatch(page, isMobile, "秋季リーグ 第3戦");
  await expect(page).toHaveURL(/\/matches\/demo-001$/);
});

const CLOSE_WAYS = {
  "close button": (page: Page) => page.getByRole("button", { name: "メニューを閉じる" }).click(),
  Escape: (page: Page) => page.keyboard.press("Escape"),
  // Fails if the sheet, not the overlay, is under the point.
  overlay: (page: Page) => sheetOverlay(page).click({ position: { x: 370, y: 400 } }),
};

const OPENERS = [
  { name: "the header menu", path: "/matches/demo-001", button: "メニューを開く", heading: "この試合から見えたこと" },
  { name: "the list prompt", path: "/matches", button: "試合一覧を開く", heading: "試合を選んでください" },
  { name: "the not-found prompt", path: "/matches/demo-999", button: "試合一覧を開く", heading: "試合が見つかりません" },
];

for (const opener of OPENERS) {
  test(`closing the phone menu opened from ${opener.name} returns focus to it`, async ({ page, isMobile }) => {
    test.skip(!isMobile, "the sidebar is always shown at 1440px");
    await page.goto(opener.path);
    await expect(page.getByRole("heading", { name: opener.heading })).toBeVisible();
    const button = page.getByRole("button", { name: opener.button });
    for (const [way, close] of Object.entries(CLOSE_WAYS)) {
      await button.click();
      await expectSheetOpened(page);
      await close(page);
      await expect(sheet(page), way).toHaveCount(0);
      await expect(sheetOverlay(page), way).toHaveCount(0);
      await expect(button, way).toBeFocused();
    }
    await expect(page).toHaveURL(new RegExp(`${opener.path}$`));
  });
}

test("the summary shows all four value kinds", async ({ page }) => {
  await page.goto("/matches/demo-001");
  const legend = page.getByText("数字の見方:").locator("..");
  for (const label of ["確定", "参考", "範囲", "出せません"]) {
    await expect(legend.getByText(label, { exact: true })).toBeVisible();
  }
  const board = page.locator("section[aria-labelledby=metrics-heading]");
  for (const label of ["確定", "参考", "範囲", "出せません"]) {
    expect(await board.getByText(label, { exact: true }).count()).toBeGreaterThan(1);
  }
});

test("an insight links to its evidence on the court map", async ({ page }) => {
  await page.goto("/matches/demo-001");
  await page.getByRole("link", { name: "コートで確かめる" }).first().click();
  await expect(page).toHaveURL(/\/matches\/demo-001\/court\?side=A/);
  await expect(page.getByRole("heading", { name: "コートで見る配球" })).toBeVisible();
});
