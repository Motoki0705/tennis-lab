import { expect, test, type Page } from "@playwright/test";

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


const switcher = (page: Page) => page.getByRole("radiogroup", { name: "振り返る選手" });
const chooser = (page: Page) => page.getByRole("region", { name: "誰の振り返りをしますか？" });
const bar = (page: Page) => page.locator("[data-analysis-bar]");
const drawer = (page: Page) => page.getByTestId("point-drawer");

/** Opens a match page and picks the player of the first chooser card; returns that player's id. */
async function openAsFirstPlayer(page: Page, match = "demo-001"): Promise<string> {
  await page.goto(`/matches/${match}`);
  await chooser(page).getByRole("button").first().click();
  await expect(switcher(page)).toBeVisible();
  const url = new URL(page.url());
  const player = url.searchParams.get("player");
  expect(player).toBeTruthy();
  return player!;
}

/** The top of an element relative to the viewport. */
const topOf = (page: Page, selector: string) =>
  page.locator(selector).evaluate((element) => Math.round(element.getBoundingClientRect().top));

test("the list and the match page, before and after choosing a player, render without console errors", async ({ page }, info) => {
  const errors = collectErrors(page);
  await page.goto("/matches");
  await expect(page.getByRole("heading", { name: "試合を選んでください" })).toBeVisible();
  await page.goto("/matches/demo-001");
  await expect(chooser(page)).toBeVisible();
  await expect(page.getByText("デモデータ").first()).toBeVisible();
  await page.waitForLoadState("networkidle");
  await page.screenshot({ path: info.outputPath(`${info.project.name}-chooser.png`), fullPage: true });
  expect(await nestedTabStops(page)).toEqual([]);

  await chooser(page).getByRole("button").first().click();
  for (const heading of ["試合の流れ", "キー数値", "どう失点したか", "ショットと打った場所", "フォームの違い", "配置と打球", "重要ポイント・ラリーの長さ", "サーブ", "配球", "ポイントと映像"]) {
    await expect(page.getByRole("heading", { name: heading, exact: true })).toBeVisible();
  }
  await expect(page.locator("[data-key-number]")).toHaveCount(4);
  await expect(page.getByTestId("data-notes")).toHaveCount(1);
  await page.waitForLoadState("networkidle");
  await page.screenshot({ path: info.outputPath(`${info.project.name}-selected.png`), fullPage: true });
  expect(errors).toEqual([]);
  expect(await nestedTabStops(page)).toEqual([]);
});

test("the page asks who to show, remembers the choice and opens the next match on the same name", async ({ page }) => {
  const errors = collectErrors(page);
  await page.goto("/matches/demo-001");
  await expect(chooser(page).getByRole("heading", { name: "誰の振り返りをしますか？" })).toBeVisible();
  await expect(chooser(page).getByRole("button")).toHaveCount(4);
  await expect(bar(page)).toHaveCount(0);
  await expect(page.getByRole("heading", { name: "キー数値" })).toHaveCount(0);

  const card = chooser(page).getByRole("button").nth(1);
  const name = (await card.getAttribute("data-player-name"))!;
  await card.click();
  await expect(switcher(page).getByRole("radio", { checked: true })).toContainText(name);
  expect(await page.evaluate(() => window.localStorage.getItem("tennis-lab.analysis.player-name"))).toBe(name);
  await expect(page.getByText(/前回選んだ/)).toHaveCount(0);

  // The same registered name plays in the next match.
  await page.goto("/matches/demo-002");
  await expect(switcher(page).getByRole("radio", { checked: true })).toContainText(name);
  await expect(page.getByText(`前回選んだ${name}を表示しています。`, { exact: false })).toBeVisible();
  await expect(page).toHaveURL(/\/matches\/demo-002\?player=/);
  expect(errors).toEqual([]);
});

test("a link to a player who did not play asks for a choice and says why", async ({ page }) => {
  await page.goto("/matches/demo-001?player=nobody");
  await expect(chooser(page)).toContainText("リンクの選手はこの試合に出ていません");
  await expect(bar(page)).toHaveCount(0);
});

test("switching players keeps the page and the place in it, with taps and with the arrow keys", async ({ page }, info) => {
  const errors = collectErrors(page);
  const first = await openAsFirstPlayer(page);
  await page.evaluate(() => Object.assign(window, { __kept: true }));
  await page.locator("#section-serve").evaluate((element) => element.scrollIntoView({ block: "start" }));
  await page.waitForTimeout(300);
  const before = await topOf(page, "#section-serve");

  const radios = switcher(page).getByRole("radio");
  await radios.nth(2).click();
  await expect(radios.nth(2)).toBeChecked();
  await expect(page).not.toHaveURL(new RegExp(`player=${first}`));
  expect(await page.evaluate(() => (window as unknown as { __kept?: boolean }).__kept)).toBe(true);
  expect(Math.abs(await topOf(page, "#section-serve") - before)).toBeLessThanOrEqual(2);
  await page.screenshot({ path: info.outputPath(`${info.project.name}-switched.png`) });

  // Arrow keys move the choice and the focus together, wrapping; Home and End jump.
  await radios.nth(2).focus();
  await page.keyboard.press("ArrowRight");
  await expect(radios.nth(3)).toBeChecked();
  await expect(radios.nth(3)).toBeFocused();
  await page.keyboard.press("ArrowRight");
  await expect(radios.nth(0)).toBeChecked();
  await page.keyboard.press("End");
  await expect(radios.nth(3)).toBeChecked();
  await page.keyboard.press("Home");
  await expect(radios.nth(0)).toBeChecked();
  await expect(page).toHaveURL(new RegExp(`player=${first}`));
  // Each switch replaced the history entry: Back leaves the match.
  await page.goBack();
  await expect(page).not.toHaveURL(/\/matches\/demo-001/);
  expect(errors).toEqual([]);
});

test("the player bar stays on top and its chips jump to each section", async ({ page, isMobile }) => {
  await openAsFirstPlayer(page);
  const width = await page.evaluate(() => window.innerWidth);
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(width);
  for (const radio of await switcher(page).getByRole("radio").all()) {
    const box = (await radio.boundingBox())!;
    expect(box.height).toBeGreaterThanOrEqual(44);
  }
  const chips = page.getByRole("navigation", { name: "節へ移動" });
  await chips.getByRole("button", { name: "配球", exact: true }).click();
  const heading = page.getByRole("heading", { name: "配球", exact: true });
  await expect(heading).toBeFocused();
  await expect.poll(async () => {
    const barBox = (await bar(page).boundingBox())!;
    const headingBox = (await heading.boundingBox())!;
    return barBox.y === 0 && headingBox.y >= barBox.y + barBox.height - 1 && headingBox.y < barBox.height + 80;
  }).toBe(true);
  await expect(chips.getByRole("button", { name: "配球", exact: true })).toHaveAttribute("aria-current", "true");
  if (isMobile) {
    // The bar carries the menu on a phone.
    await expect(page.locator("[data-app-header]")).toBeHidden();
    const menu = bar(page).getByRole("button", { name: "メニューを開く" });
    await menu.click();
    await expectSheetOpened(page);
    await page.keyboard.press("Escape");
    await expect(sheet(page)).toHaveCount(0);
    await expect(menu).toBeFocused();
  }
});

test("a grid cell opens its shots in the drawer, which steps through them and keeps the point in the URL", async ({ page }, info) => {
  const errors = collectErrors(page);
  await openAsFirstPlayer(page);
  const cell = page.locator("[data-grid-cell]").first();
  await cell.scrollIntoViewIfNeeded();
  await cell.click();
  await expect(drawer(page)).toBeVisible();
  const items = drawer(page).getByRole("list").getByRole("button");
  const count = await items.count();
  expect(count).toBeGreaterThan(0);
  await items.first().click();
  await expect(page).toHaveURL(/[?&]point=[^&]+&shot=/);
  await expect(drawer(page).getByTestId("point-detail")).toBeVisible();
  await expect(drawer(page).locator('[data-shot][aria-pressed="true"]')).toHaveCount(1);
  await page.screenshot({ path: info.outputPath(`${info.project.name}-drawer.png`) });
  if (count > 1) {
    const url = page.url();
    await drawer(page).getByRole("button", { name: "次へ" }).click();
    await expect(page).not.toHaveURL(url);
    await drawer(page).getByRole("button", { name: "前へ" }).click();
    await expect(page).toHaveURL(url);
  }
  await drawer(page).getByRole("button", { name: "閉じる" }).click();
  await expect(drawer(page)).toBeHidden();
  await expect(page).not.toHaveURL(/[?&]point=/);
  await expect(page).toHaveURL(/[?&]player=/);

  // A direct link opens the point, with or without a chosen player.
  await page.goto("/matches/demo-001?point=demo-001-p5");
  await expect(drawer(page).getByRole("heading", { name: "ポイント 5", exact: true })).toBeVisible();
  await page.goto("/matches/demo-001?point=demo-001-p999");
  await expect(drawer(page)).toContainText("指定されたポイントはこの試合にありません。");
  expect(errors).toEqual([]);
});

test("a formation card opens its shots in the drawer, and the cards beyond the first four wait behind ほかの配置", async ({ page }, info) => {
  const errors = collectErrors(page);
  await openAsFirstPlayer(page);
  const section = page.locator("#section-formation");
  await section.scrollIntoViewIfNeeded();
  const cards = section.locator("[data-formation]");
  const shown = await cards.count();
  expect(shown).toBeGreaterThan(0);
  const more = section.getByRole("button", { name: /^ほかの配置（\d+）$/ });
  if (await more.count()) {
    const rest = Number((await more.textContent())!.match(/\d+/)![0]);
    await more.click();
    await expect(cards).toHaveCount(shown + rest);
    await section.getByRole("button", { name: "主な配置だけにする" }).click();
    await expect(cards).toHaveCount(shown);
  }
  // Every card fits the phone width and is a large press target.
  const width = await page.evaluate(() => window.innerWidth);
  for (const card of await cards.all()) {
    const box = (await card.boundingBox())!;
    expect(box.x + box.width).toBeLessThanOrEqual(width);
    expect(box.height).toBeGreaterThanOrEqual(44);
  }
  await section.screenshot({ path: info.outputPath(`${info.project.name}-formation.png`) });
  const card = cards.first();
  const label = (await card.getAttribute("aria-label"))!;
  const total = Number(label.match(/: (\d+)本/)![1]);
  await card.click();
  await expect(drawer(page)).toBeVisible();
  await expect(drawer(page)).toContainText("相手");
  // Each shot of the arrangement is in the list.
  await expect(drawer(page).getByRole("list").getByRole("button")).toHaveCount(total);
  await drawer(page).getByRole("list").getByRole("button").first().click();
  await expect(page).toHaveURL(/[?&]point=[^&]+&shot=/);
  expect(errors).toEqual([]);
});

test("今日の3つ cites the player's own numbers and jumps to the section it comes from", async ({ page }) => {
  await openAsFirstPlayer(page);
  const insights = page.getByTestId("insights");
  await expect(insights.getByRole("heading", { name: /^今日の[1-3]つ$/ })).toBeVisible();
  const cards = insights.getByRole("listitem");
  const count = await cards.count();
  expect(count).toBeGreaterThan(0);
  expect(count).toBeLessThanOrEqual(3);
  const link = cards.first().getByRole("link");
  const target = (await link.getAttribute("href"))!;
  await link.click();
  await expect(page.locator(`${target} h2`)).toBeFocused();
});

test("the name and value on a comparison mark stay on the screen, at both ends of the scale", async ({ page }) => {
  await openAsFirstPlayer(page);
  const width = page.viewportSize()!.width;
  const marks = await page.getByTestId("comparison-scale").getByRole("button").all();
  expect(marks.length).toBeGreaterThan(4);
  for (const mark of marks) {
    await mark.focus();
    const tooltip = page.getByRole("tooltip");
    const name = (await mark.getAttribute("aria-label"))!;
    await expect(tooltip).toHaveText(name);
    const box = (await tooltip.boundingBox())!;
    expect(box.x, name).toBeGreaterThanOrEqual(0);
    expect(box.x + box.width, name).toBeLessThanOrEqual(width);
    // The mark is still under its own text.
    const at = (await mark.boundingBox())!;
    expect(at.x + at.width / 2, name).toBeGreaterThanOrEqual(box.x - 1);
    expect(at.x + at.width / 2, name).toBeLessThanOrEqual(box.x + box.width + 1);
  }
});

test("the first tap on a comparison mark shows its name and value, and the next one hides them", async ({ page, isMobile }) => {
  test.skip(!isMobile, "a mouse shows them on hover");
  await openAsFirstPlayer(page);
  // Close values overlap. The selected player's mark is drawn last, so nothing covers it.
  const mark = page.getByTestId("comparison-scale").first().getByRole("button").last();
  const tooltip = page.getByRole("tooltip");
  await mark.tap();
  // The browser reports the emulated mouse as gone after the tap; the text has to outlast that.
  await page.waitForTimeout(300);
  await expect(tooltip).toHaveText((await mark.getAttribute("aria-label"))!);
  await mark.tap();
  await expect(tooltip).toHaveCount(0);
});

test("a mouse over a comparison mark shows its name and value until it leaves", async ({ page, isMobile }) => {
  test.skip(isMobile, "a touch screen shows them on a tap");
  await openAsFirstPlayer(page);
  const mark = page.getByTestId("comparison-scale").first().getByRole("button").last();
  const tooltip = page.getByRole("tooltip");
  await mark.hover();
  await expect(tooltip).toHaveText((await mark.getAttribute("aria-label"))!);
  await page.mouse.move(0, 0);
  await expect(tooltip).toHaveCount(0);
});

test("the pair marker of the flow is announced as the pair, not as a letter", async ({ page }) => {
  await openAsFirstPlayer(page);
  // The demo's first game is served by pair B, the second by pair A.
  const servers = page.locator("#section-flow").getByRole("img");
  await expect(servers.nth(0)).toHaveAccessibleName("ペアB");
  await expect(servers.nth(1)).toHaveAccessibleName("ペアA");
});

test("game flow dots are drawn at 28px with a 44px press area", async ({ page }) => {
  await openAsFirstPlayer(page);
  const dot = page.locator("[data-point-dot]").first();
  await dot.scrollIntoViewIfNeeded();
  const sizes = await dot.evaluate((element) => {
    const after = getComputedStyle(element, "::after");
    const box = element.getBoundingClientRect();
    return {
      drawn: [box.width, box.height],
      press: [box.width - parseFloat(after.left) - parseFloat(after.right), box.height - parseFloat(after.top) - parseFloat(after.bottom)],
      position: after.position,
    };
  });
  expect(sizes.drawn).toEqual([28, 28]);
  expect(sizes.position).toBe("absolute");
  expect(sizes.press[0]).toBeGreaterThanOrEqual(44);
  expect(sizes.press[1]).toBeGreaterThanOrEqual(44);
  // A press just outside the drawn dot still reaches it.
  const reached = await dot.evaluate((element) => {
    const box = element.getBoundingClientRect();
    const hit = document.elementFromPoint(box.left + box.width / 2, box.top - 6);
    return hit === element || element.contains(hit);
  });
  expect(reached).toBe(true);
});

test("numbers from under ten items are counts, and a strict-only match says so once", async ({ page }) => {
  await openAsFirstPlayer(page);
  const main = page.getByRole("main");
  await expect(main.getByText(/^\d本中\d本$/).first()).toBeVisible();
  await expect(main).not.toContainText(/算出不可|集計の詳細|推定の根拠|厳格な集計の範囲/);
  await expect(main.getByRole("radiogroup", { name: "統計の集計方法" })).toHaveCount(0);
  await expect(main.getByText(/この試合は推定で補った集計がないため/)).toHaveCount(0);
  await page.goto("/matches/demo-002");
  await expect(main.getByText(/この試合は推定で補った集計がないため/)).toHaveCount(1);
});

test("choosing matches keeps the sidebar selection, also through back and forward", async ({ page, isMobile }) => {
  const errors = collectErrors(page);
  await page.goto("/matches");
  await chooseMatch(page, isMobile, "練習試合");
  await expect(page).toHaveURL(/\/matches\/demo-002$/);
  await chooser(page).getByRole("button").first().click();
  await expect(page).toHaveURL(/\/matches\/demo-002\?player=/);
  await chooseMatch(page, isMobile, "新人戦 2回戦");
  await expect(page).toHaveURL(/\/matches\/demo-003/);
  await openSidebar(page, isMobile);
  await expect(matchLink(page, "新人戦 2回戦")).toHaveAttribute("aria-current", "page");
  await expect(sidebar(page).locator("a[aria-current]")).toHaveCount(1);
  await closeSidebar(page, isMobile);

  await page.goBack();
  await expect(page).toHaveURL(/\/matches\/demo-002\?player=/);
  await expect(switcher(page)).toBeVisible();
  await page.goBack();
  await expect(page).toHaveURL(/\/matches$/);
  await expect(page.getByRole("heading", { name: "試合を選んでください" })).toBeVisible();
  await page.goForward();
  await expect(page).toHaveURL(/\/matches\/demo-002\?player=/);
  expect(errors).toEqual([]);
});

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
  { name: "the list prompt", path: "/matches", button: "試合一覧を開く", heading: "試合を選んでください" },
  { name: "the not-found prompt", path: "/matches/demo-999", button: "試合一覧を開く", heading: "試合が見つかりません" },
  { name: "the chooser's header menu", path: "/matches/demo-001", button: "メニューを開く", heading: "誰の振り返りをしますか？" },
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

