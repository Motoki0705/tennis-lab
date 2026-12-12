import { expect, test, type Page } from "@playwright/test";

const SCREENS = [
  { name: "list", path: "/matches", heading: "試合を選んでください" },
  { name: "summary", path: "/matches/demo-001", heading: "この試合から見えたこと" },
  { name: "court", path: "/matches/demo-001/court", heading: "コートで見る配球" },
  { name: "strokes", path: "/matches/demo-001/strokes", heading: "ショットの種類で比べる" },
  { name: "zones", path: "/matches/demo-001/zones", heading: "打った場所で比べる" },
  { name: "positions", path: "/matches/demo-001/positions", heading: "ポジショニング分析" },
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

async function expectSelected(page: Page, isMobile: boolean, title: string, segment: "" | "court" | "strokes" | "zones" | "points") {
  const label = { "": "まとめ", court: "コート分析", strokes: "ショット別", zones: "エリア別", points: "ポイントと映像" }[segment];
  await expect(tab(page, label)).toHaveAttribute("aria-current", "page");
  await openSidebar(page, isMobile);
  await expect(matchLink(page, title)).toHaveAttribute("aria-current", segment === "" ? "page" : "true");
  await expect(sidebar(page).locator("a[aria-current]")).toHaveCount(1);
  await closeSidebar(page, isMobile);
}

/**
 * Controls (links, buttons, radios) that hold another tab stop inside. A
 * radio group then needs more than one Tab to leave, and the inner stop is
 * announced as part of the control.
 */
function nestedTabStops(page: Page) {
  return page.evaluate(() => {
    const controls = "a[href], button, [role=button], [role=radio], [role=tab], [role=link], [role=checkbox], [role=option], [role=menuitem], [role=switch]";
    const stops = "a[href], button, input, select, textarea, [tabindex]:not([tabindex='-1']), [contenteditable='true']";
    return [...document.querySelectorAll(controls)].flatMap((control) =>
      [...control.querySelectorAll(stops)].map((inner) => `${control.outerHTML.slice(0, 80)} holds ${inner.outerHTML.slice(0, 80)}`),
    );
  });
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
    expect(await nestedTabStops(page)).toEqual([]);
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

test("the positioning tab compares all three phases and opens the exact point using the keyboard", async ({ page, isMobile }) => {
  await page.goto("/matches/demo-001");
  await openSidebar(page, isMobile);
  await expect(sidebar(page).getByRole("link", { name: "サーブ分析", exact: true })).toHaveAttribute("href", "/matches/demo-001/serve");
  await sidebar(page).getByRole("link", { name: "ポジショニング", exact: true }).click();
  await expect(sheet(page)).toHaveCount(0);
  await expect(page).toHaveURL(/\/matches\/demo-001\/positions$/);
  const frame = page.getByTestId("viz-frame");
  await expect(frame).toHaveAttribute("data-viz-phase", "ready", { timeout: 15_000 });
  await tab(page, "まとめ").click();
  await expect(page.getByRole("heading", { name: "この試合から見えたこと" })).toBeVisible();
  await tab(page, "ポジショニング").click();
  await expect(tab(page, "ポジショニング")).toHaveAttribute("aria-current", "page");
  await expect(frame).toHaveAttribute("data-viz-phase", "ready", { timeout: 15_000 });
  const groups = page.getByTestId("position-panel-labels");
  await expect(groups.getByText("得点したポイント", { exact: true })).toBeVisible();
  await expect(groups.getByText("失点したポイント", { exact: true })).toBeVisible();
  const distribution = page.getByRole("region", { name: "位置の分布" });
  const summary = distribution.getByText("表示の内訳", { exact: true });
  const coverage = distribution.getByTestId("coverage-note");
  const qualityCounts = distribution.getByText(/観測した位置 \d+点/);
  const densityNote = distribution.getByText(/^密度は位置の集まり具合/);
  await expect(distribution.getByTestId("position-legend")).not.toContainText(/\d+点/);
  await expect(coverage).toBeHidden();
  await expect(qualityCounts).toBeHidden();
  await expect(densityNote).toBeHidden();
  await summary.press("Enter");
  await expect(coverage).toBeVisible();
  await expect(coverage).toContainText(/表示 \d+点／全 \d+点.*選手を観測できない/);
  await expect(qualityCounts).toBeVisible();
  await expect(qualityCounts).toContainText(/推定した位置 \d+点・観測か推定か不明 \d+点/);
  await expect(densityNote).toBeVisible();
  const zones = page.getByRole("table", { name: "デモペアAのエリア別の位置割合" });
  await expect(zones.getByRole("cell").first()).toHaveText(/^\d+%$/);
  await expect(page.getByRole("table", { name: "デモペアBのエリア別の位置割合" })).toBeVisible();
  const serveRates = await zones.locator("tbody").innerText();

  const phase = page.getByRole("radiogroup", { name: "局面" });
  const serve = phase.getByRole("radio", { name: "サーブ打点" });
  const shot = phase.getByRole("radio", { name: "打球打点" });
  const end = phase.getByRole("radio", { name: "ポイント終了" });
  await expect(serve).toBeChecked();
  await serve.press("ArrowRight");
  await expect(shot).toBeChecked();
  await expect(shot).toBeFocused();
  await expect(frame).toHaveAccessibleName("打球打点の選手位置");
  await expect.poll(() => zones.locator("tbody").innerText()).not.toBe(serveRates);
  await shot.press("End");
  await expect(end).toBeChecked();
  await expect(frame).toHaveAccessibleName("ポイント終了の選手位置");
  await expect(coverage).toContainText("ポイントの終了時刻が不明");
  await summary.press("Enter");
  await expect(coverage).toBeHidden();
  await page.getByText("集計の内訳", { exact: true }).first().click();
  await expect(page.getByText(/エリア判定済み/).filter({ visible: true })).toHaveCount(2);
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(page.viewportSize()!.width);

  await end.press("Home");
  await expect(serve).toBeFocused();
  await serve.press("Tab");
  const display = page.getByRole("radiogroup", { name: "表示" });
  const both = display.getByRole("radio", { name: "点と密度" });
  await expect(both).toBeFocused();
  await both.press("End");
  await expect(display.getByRole("radio", { name: "密度", exact: true })).toBeChecked();
  await expect(page.getByTestId("density-key")).toBeVisible();
  await page.keyboard.press("ArrowLeft");
  await expect(display.getByRole("radio", { name: "点", exact: true })).toBeChecked();
  await expect(page.getByTestId("density-key")).toHaveCount(0);

  const picker = page.getByRole("combobox", { name: "位置を選ぶ" });
  await picker.press("End");
  const selection = page.getByTestId("selection-card");
  await expect(selection).toContainText("第61ポイント 第1打");
  await selection.getByRole("button", { name: "このポイントを開く" }).press("Enter");
  await expect(page).toHaveURL(/\/matches\/demo-001\/points\?point=demo-001-p61$/);
  await expect(page.getByRole("heading", { name: "ポイントを1つずつ見る" })).toBeVisible();
  await expect(page.locator('button[aria-current="true"]')).toContainText(/^61/);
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

test("the statistics selector switches saved readings and explains a strict-only match", async ({ page, isMobile }, info) => {
  const errors = collectErrors(page);
  const picker = page.getByRole("radiogroup", { name: "統計の集計方法" });
  const best = picker.getByRole("radio", { name: "最善推定" });
  const strict = picker.getByRole("radio", { name: "strict" });
  const board = page.getByRole("region", { name: "数字で比べる" });
  const rate = board.locator("summary").filter({ has: page.getByText("得点率", { exact: true }) });
  const marks = page.getByRole("img", { name: /^推定で補った入力/ });
  async function capture(name: string) {
    await page.evaluate(() => document.fonts.ready);
    const header = page.locator("main section").first();
    const top = (await header.boundingBox())!;
    const last = (await rate.boundingBox())!;
    await page.screenshot({
      path: info.outputPath(`${info.project.name}-${name}.png`), animations: "disabled", fullPage: true, scale: "css",
      clip: { x: top.x, y: top.y, width: top.width, height: last.y + last.height - top.y },
    });
  }

  await page.goto("/matches/demo-001");
  await expect(best).toBeChecked();
  await expect(rate).toContainText("41%");
  await expect(rate.getByRole("img", { name: "推定で補った入力 4件" })).toHaveCount(2);
  await capture("best-estimate");
  await strict.click();
  await expect(strict).toBeChecked();
  await expect(rate).toContainText("45%");
  await expect(marks).toHaveCount(0);
  await capture("strict");
  await tab(page, "ショット別").click();
  await expect(page).toHaveURL(/\/strokes\?estimationMode=strict$/);
  await expect(page.getByRole("heading", { name: "ショットの種類で比べる" })).toBeVisible();
  await expect(strict).toBeChecked();
  await expect(marks).toHaveCount(0);
  await tab(page, "まとめ").click();
  await expect(rate).toContainText("45%");
  await best.click();
  await expect(best).toBeChecked();
  await expect(rate).toContainText("41%");

  await chooseMatch(page, isMobile, "練習試合");
  await expect(page.getByText(/最善推定の集計がないため/)).toContainText("strict");
  await expect(picker).toHaveCount(0);
  await expect(rate).toBeVisible();
  await expect(marks).toHaveCount(0);
  await capture("strict-only");
  expect(errors).toEqual([]);
});

test("the summary displays one number and keeps its original interval behind a disclosure", async ({ page, isMobile }, info) => {
  await page.goto("/matches/demo-001");
  const board = page.locator("section[aria-labelledby=metrics-heading]");
  const details = board.locator("details").filter({ has: page.getByText("得点率", { exact: true }) });
  const interval = details.getByText(/^厳格な集計の範囲/).first();
  await expect(interval).toBeHidden();
  const row = details.locator("summary");
  await expect(row.getByText(/^\d+%$/)).toHaveCount(2);
  if (isMobile) {
    await row.tap();
  } else {
    await row.scrollIntoViewIfNeeded();
    await row.focus();
    await expect(row).toBeFocused();
    await page.keyboard.press("Enter");
  }
  await expect(interval).toBeVisible();
  await expect(details.getByText(/勝敗の推定/).first()).toBeVisible();
  await expect(details.getByText(/勝敗を集計できたポイント/)).toBeVisible();
  await details.evaluate((node) => node.scrollIntoView({ block: "center" }));
  await page.screenshot({ path: info.outputPath(`${info.project.name}-metric-details.png`), animations: "disabled" });
});

test("phone tabs, court filters and adjacent points can be reached with taps", async ({ page, isMobile }, info) => {
  test.skip(!isMobile, "exercise touch controls at 390px");
  const errors = collectErrors(page);
  await page.goto("/matches/demo-001");
  const pointTab = tab(page, "ポイントと映像");
  await expect(pointTab).toBeInViewport({ ratio: 1 });
  expect((await pointTab.boundingBox())?.height).toBeGreaterThanOrEqual(44);
  await tab(page, "コート分析").tap();
  await expect(page.getByRole("heading", { name: "コートで見る配球" })).toBeVisible();

  const filters = page.getByRole("button", { name: /^絞り込み/ });
  const rallies = page.getByRole("radiogroup", { name: "打球の種類" }).getByRole("radio", { name: "ラリー" });
  await expect(filters).toHaveAttribute("aria-expanded", "false");
  await expect(rallies).toBeHidden();
  await filters.tap();
  await expect(rallies).toBeVisible();
  await rallies.tap();
  await expect(page).toHaveURL(/role=rally/);
  await expect(rallies).toBeChecked();
  await page.screenshot({ path: info.outputPath("sp-court-filters-open.png"), animations: "disabled" });
  await filters.tap();
  await expect(filters).toContainText("ラリー");
  await expect(rallies).toBeHidden();

  await pointTab.tap();
  await expect(page.getByRole("heading", { name: "ポイントを1つずつ見る" })).toBeVisible();
  const points = page.getByRole("list", { name: "ポイント一覧" });
  await expect(filters).toHaveAttribute("aria-expanded", "false");
  await filters.tap();
  const winner = page.getByRole("combobox", { name: "得点したペア" });
  await winner.selectOption("A");
  await expect(page).toHaveURL(/winner=A/);
  await filters.tap();
  await expect(winner).toBeHidden();
  await points.getByRole("button").first().tap();
  await expect(page).toHaveURL(/point=/);
  const firstUrl = page.url();
  const previous = page.getByRole("button", { name: "前のポイント" });
  const next = page.getByRole("button", { name: "次のポイント" });
  await expect(previous).toBeDisabled();
  await expect(next).toBeInViewport({ ratio: 1 });
  expect((await next.boundingBox())?.height).toBeGreaterThanOrEqual(44);
  await next.tap();
  await expect(page).not.toHaveURL(firstUrl);
  await expect(page).toHaveURL(/winner=A.*point=/);
  await expect(points.getByRole("button").nth(1)).toHaveAttribute("aria-current", "true");
  const details = page.getByRole("heading", { name: /^ポイント \d+$/ });
  await expect(details).toBeInViewport({ ratio: 1 });
  await page.screenshot({ path: info.outputPath("sp-adjacent-point.png"), animations: "disabled" });
  await previous.tap();
  await expect(page).toHaveURL(firstUrl);
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBe(390);
  expect(errors).toEqual([]);
});

test("the loss chart includes inferred winners and discloses confirmed counts", async ({ page }) => {
  await page.goto("/matches/demo-001");
  const breakdown = page.getByRole("region", { name: "どうやって失点したか" });
  const labels = breakdown.locator(".recharts-label-list text");
  const table = breakdown.getByRole("table", { name: "確定した失点", includeHidden: true });
  await expect(labels.first()).toBeVisible();
  await expect(table).toBeHidden();
  await breakdown.getByText("集計の詳細", { exact: true }).click();
  await expect(table).toBeVisible();
  await expect(breakdown.getByText(/勝敗の推定/).first()).toBeVisible();
  const confirmed = (await table.getByRole("cell").allTextContents()).map(Number).reduce((sum, count) => sum + count, 0);
  // Zero-width bars have no labels. B's five visible bars use the four winners for exclusion.
  const groups = breakdown.locator(".recharts-label-list");
  await expect(groups.nth(0).locator("text").filter({ hasText: / 推定$/ })).toHaveCount(6);
  await expect(groups.nth(1).locator("text").filter({ hasText: / 推定$/ })).toHaveCount(5);
  const practical = (await labels.allTextContents()).map((label) => Number(label.replace(/ 推定$/, ""))).reduce((sum, count) => sum + count, 0);
  expect(practical).toBeGreaterThan(confirmed);
  await page.getByRole("radio", { name: "strict" }).click();
  await expect(labels.first()).toBeVisible();
  await expect(labels.filter({ hasText: / 推定$/ })).toHaveCount(0);
});

test("an insight links to its evidence on the court map", async ({ page }) => {
  await page.goto("/matches/demo-001");
  await page.getByRole("link", { name: "コートで確かめる" }).first().click();
  await expect(page).toHaveURL(/\/matches\/demo-001\/court\?side=A/);
  await expect(page.getByRole("heading", { name: "コートで見る配球" })).toBeVisible();
});

const SCALAR_RATE = /^(\d+(\.\d+)?%|—)$/;

test("the stroke screen displays scalar rates and opens their evidence on demand", async ({ page }, info) => {
  const errors = collectErrors(page);
  await page.goto("/matches/demo-001/strokes");
  const cards = page.getByRole("region", { name: "種類ごとの比較" }).getByRole("article");
  await expect(cards).toHaveCount(5);
  for (const [i, label] of ["フォア", "バック", "フォアボレー", "バックボレー", "スマッシュ"].entries()) {
    const card = cards.nth(i);
    await expect(card.getByRole("heading")).toHaveText(label);
    const rate = card.getByText("ミス率", { exact: true }).locator("..");
    await expect(rate.getByText(SCALAR_RATE)).toBeVisible();
    await expect(card.locator("details[open]")).toHaveCount(0);
  }
  const forehand = cards.first();
  const missDetails = forehand.locator("details").filter({ has: page.locator('dl[aria-label="ミスの内訳"]') });
  await expect(missDetails.locator("dl")).toBeHidden();
  await missDetails.locator("summary").click();
  await expect(missDetails.getByText(/^厳格な集計の範囲/)).toBeVisible();
  await expect(missDetails.locator("dd")).toHaveCount(4);
  await expect(missDetails.getByText(/^推定・自動判定を使った観測/)).toBeVisible();

  const height = forehand.getByRole("group", { name: "打点の高さ" });
  const dots = height.getByText(/^点: 図に出せる\d+本（座標を出せない打球 [1-9]\d*本）／平均: 採用\d+本/);
  await expect(dots).toBeHidden();
  await height.locator("summary").click();
  await expect(dots).toBeVisible();
  const lefts = await page.locator("[role=group] [style*='left']").evaluateAll((els) => els.map((e) => parseFloat((e as HTMLElement).style.left)));
  expect(lefts.length).toBeGreaterThan(0);
  for (const left of lefts) expect(left >= 0 && left <= 100, `${left}%`).toBe(true);
  const coverage = page.locator("details").filter({ has: page.locator("summary").filter({ hasText: "試合全体のデータの範囲" }) });
  await coverage.locator("summary").click();
  await expect(coverage.getByText(/センターボレー/).first()).toBeVisible();
  await page.getByRole("radiogroup", { name: "打ったペア" }).getByRole("radio").nth(1).click();
  await expect(page).toHaveURL(/side=B/);
  // Arrow keys move the stroke choice and the focus together, wrapping at the ends.
  const strokes = page.getByRole("radiogroup", { name: "種類を切り替える" });
  await strokes.getByRole("radio", { checked: true }).focus();
  await page.keyboard.press("ArrowLeft");
  await expect(page).toHaveURL(/stroke=smash/);
  await expect(strokes.getByRole("radio", { name: "スマッシュ", exact: true })).toBeFocused();
  await page.keyboard.press("Home");
  await expect(strokes.getByRole("radio", { name: "フォア", exact: true })).toBeFocused();
  await expect(strokes.getByRole("radio", { name: "フォア", exact: true })).toHaveAttribute("aria-checked", "true");
  await page.keyboard.press("ArrowRight");
  await expect(page).toHaveURL(/stroke=backhand/);
  await expect(strokes.getByRole("radio", { name: "バック", exact: true })).toBeFocused();
  // Only the chosen stroke is in the tab order.
  await expect(strokes.locator("[tabindex='0']")).toHaveCount(1);
  await expect(page.getByRole("heading", { name: "バックを詳しく見る" })).toBeVisible();
  // Ground strokes are never hit at the net in the demo: that zone shows a dash, not a zero, and still
  // counts the backhands whose zone is unresolved, which might belong to it.
  const netFront = page.getByRole("listitem").filter({ hasText: /^ネット前/ });
  await expect(netFront.getByText("—")).toBeVisible();
  const boundaryReason = netFront.getByText("打点がエリアの境目にかかっていた", { exact: true });
  await expect(boundaryReason).toBeHidden();
  await netFront.locator("summary").click();
  await expect(boundaryReason).toBeVisible();
  await expect(netFront.getByText("打った瞬間の前後の記録が不足していた", { exact: true })).toBeVisible();
  await expect(netFront).not.toContainText("理由の詳細を表示できません。");
  const items = page.getByRole("region", { name: "バックを詳しく見る" }).getByRole("list", { name: "打球の一覧" }).getByRole("listitem");
  await expect(items.first()).toBeVisible();
  for (const item of await items.all()) await expect(item.locator("[aria-description]")).toHaveCount(1);
  await page.screenshot({ path: info.outputPath(`${info.project.name}-strokes-backhand.png`), fullPage: true });
  expect(errors).toEqual([]);
});

test("a shot in the stroke list opens its point with the shot selected", async ({ page }) => {
  await page.goto("/matches/demo-001/strokes?stroke=backhand&result=miss");
  await expect(page.getByRole("radio", { name: "ミス", exact: true })).toHaveAttribute("aria-checked", "true");
  const detail = page.getByRole("region", { name: "バックを詳しく見る" });
  const first = detail.getByRole("list", { name: "打球の一覧" }).getByRole("listitem").first();
  await expect(first).toContainText(/ネット|アウト/);
  await first.getByRole("button").click();
  await expect(page).toHaveURL(/shot=/);
  await expect(first.getByRole("button")).toHaveAttribute("aria-pressed", "true");
  const shotId = new URL(page.url()).searchParams.get("shot");
  await first.getByRole("link", { name: /映像を見る/ }).click();
  await expect(page).toHaveURL(new RegExp(`/matches/demo-001/points\\?point=demo-001-p\\d+&shot=${shotId}`));
  await expect(page.getByRole("heading", { name: "ポイントを1つずつ見る" })).toBeVisible();
  // The previous screen may stay mounted but hidden, so only visible buttons count.
  const pressed = page.locator("button[aria-pressed=true]").filter({ visible: true });
  await expect(pressed).toHaveCount(1);
  const index = /-s(\d+)$/.exec(shotId ?? "")?.[1];
  expect(index).toBeTruthy();
  await expect(pressed.locator("span").first()).toHaveText(index ?? "");
});

test("the zone screen chooses a contact zone on the court and from the list", async ({ page }, info) => {
  const errors = collectErrors(page);
  await page.goto("/matches/demo-001/zones");
  // The zone radios sit over the court picture, outside its image role.
  const court = page.getByRole("radiogroup", { name: "打った場所のエリア" });
  await expect(court.getByRole("radio")).toHaveCount(5);
  await expect(page.getByRole("img", { name: /から打ったボールの通り道と着地点$/ }).getByRole("radio")).toHaveCount(0);
  await expect(court.getByRole("radio", { checked: true })).toHaveAccessibleName("ベースライン");
  await expect(page.getByRole("heading", { name: "ベースライン付近から打ったショット", exact: true })).toBeVisible();

  const netFront = court.getByRole("radio", { name: "ネット前", exact: true });
  await netFront.click();
  await expect(page).toHaveURL(/zone=net_front/);
  await expect(page.getByRole("heading", { name: "ネット前から打ったショット", exact: true })).toBeVisible();
  await expect(page.getByRole("radiogroup", { name: "エリアを選ぶ" }).getByRole("radio", { checked: true })).toContainText("ネット前");

  // A click on the band itself, at its right edge away from the shot marks, also chooses the zone.
  const picture = await page.getByRole("img", { name: /から打ったボールの通り道と着地点$/ }).boundingBox();
  const serviceLine = await court.getByRole("radio", { name: "サービスライン", exact: true }).boundingBox();
  if (!picture || !serviceLine) throw new Error("the court is not drawn");
  await page.mouse.click(picture.x + picture.width - 4, serviceLine.y + serviceLine.height / 2);
  await expect(page).toHaveURL(/zone=service_line/);
  await netFront.click();
  await expect(page).toHaveURL(/zone=net_front/);

  // From the result filter, Tab enters the court's zones at the chosen one; arrows move the choice and the focus.
  const outline = (radio: typeof netFront) => radio.evaluate((el) => getComputedStyle(el).outlineStyle);
  await page.getByRole("radiogroup", { name: "コート図と一覧に出す打球" }).getByRole("radio", { checked: true }).focus();
  await page.keyboard.press("Tab");
  await expect(netFront).toBeFocused();
  expect(await outline(netFront)).toBe("solid");
  await page.keyboard.press("ArrowDown");
  await expect(page).toHaveURL(/zone=service_line/);
  const focused = court.getByRole("radio", { name: "サービスライン", exact: true });
  await expect(focused).toBeFocused();
  await expect(focused).toHaveAttribute("aria-checked", "true");
  // The focus ring is on the focused radio only, so the current focus can be told apart.
  expect(await outline(focused)).toBe("solid");
  expect(await outline(netFront)).toBe("none");
  await page.keyboard.press("End");
  await expect(court.getByRole("radio", { name: "後方", exact: true })).toBeFocused();
  await expect(page).toHaveURL(/zone=behind_baseline/);
  await page.keyboard.press("Home");
  await expect(netFront).toBeFocused();
  await expect(page).toHaveURL(/zone=net_front/);
  // The chosen zone is a white pill; the focus ring is drawn around it in another colour.
  await expect(netFront).toHaveCSS("background-color", "rgb(255, 255, 255)");
  await page.screenshot({ path: info.outputPath(`${info.project.name}-zones-court-focus.png`) });
  // Leaving the group keeps the choice but drops the ring: selection and focus look different.
  await page.keyboard.press("Tab");
  await expect(netFront).not.toBeFocused();
  await expect(netFront).toHaveAttribute("aria-checked", "true");
  expect(await outline(netFront)).toBe("none");

  // The list enters at the chosen zone and has one tab stop.
  const list = page.getByRole("radiogroup", { name: "エリアを選ぶ" });
  await list.getByRole("radio", { checked: true }).focus();
  await expect(list.getByRole("radio", { checked: true })).toBeFocused();
  await expect(list.getByRole("radio", { checked: true })).toContainText("ネット前");
  await expect(list.locator("[tabindex]:not([tabindex='-1'])")).toHaveCount(1);
  await page.keyboard.press("ArrowDown");
  await expect(page).toHaveURL(/zone=service_line/);
  await expect(list.getByRole("radio", { name: /^サービスライン付近/ })).toBeFocused();
  await page.keyboard.press("Tab");
  await expect(list.locator(":focus")).toHaveCount(0);
  expect(await page.evaluate(() => document.activeElement?.closest("[aria-labelledby='zone-detail']") !== null)).toBe(true);
  await list.getByRole("radio", { name: /中間/ }).click();
  await expect(page).toHaveURL(/zone=midcourt/);
  const zoneRows = list.getByRole("radio");
  await expect(zoneRows).toHaveCount(5);
  for (const row of await zoneRows.all()) await expect(row.getByText(SCALAR_RATE)).toBeVisible();
  const detail = page.getByRole("region", { name: "中間から打ったショット", exact: true });
  const breakdown = detail.locator('dl[aria-label="ミスの内訳"]');
  await expect(breakdown).toBeHidden();
  await breakdown.locator("xpath=ancestor::details").locator("summary").click();
  await expect(breakdown).toBeVisible();
  await expect(breakdown.locator("dd")).toHaveCount(4);
  await page.screenshot({ path: info.outputPath(`${info.project.name}-zones-midcourt.png`), fullPage: true });
  expect(errors).toEqual([]);
});
