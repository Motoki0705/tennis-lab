import { expect, test, type Page } from "@playwright/test";

const SCREENS = [
  { name: "list", path: "/matches", heading: "試合を選んでください" },
  { name: "summary", path: "/matches/demo-001", heading: "この試合から見えたこと" },
  { name: "court", path: "/matches/demo-001/court", heading: "コートで見る配球" },
  { name: "strokes", path: "/matches/demo-001/strokes", heading: "ショットの種類で比べる" },
  { name: "zones", path: "/matches/demo-001/zones", heading: "打った場所で比べる" },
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
const matchLink = (page: Page, title: string) => sidebar(page).getByRole("link", { name: new RegExp(`^${title}`) });
const tab = (page: Page, label: string) =>
  page.getByRole("navigation", { name: "試合の表示切り替え" }).getByRole("link", { name: label, exact: true });

/** On a phone the sidebar is a sheet behind the menu button; at 1440px it is always shown. */
async function openSidebar(page: Page, isMobile: boolean) {
  if (!isMobile) return;
  await expect(sheet(page)).toHaveCount(0);
  await page.getByRole("button", { name: "メニューを開く" }).click();
  await expect(sheet(page)).toBeVisible();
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
  overlay: (page: Page) => page.mouse.click(370, 400),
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
      await expect(sheet(page), way).toBeVisible();
      await close(page);
      await expect(sheet(page), way).toHaveCount(0);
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

const KIND_LABELS = ["確定", "参考", "範囲", "出せません"];

test("the stroke screen compares the five strokes with value kinds and counts", async ({ page }, info) => {
  const errors = collectErrors(page);
  await page.goto("/matches/demo-001/strokes");
  const cards = page.getByRole("region", { name: "種類ごとの比較" }).getByRole("article");
  await expect(cards).toHaveCount(5);
  for (const [i, label] of ["フォア", "バック", "フォアボレー", "バックボレー", "スマッシュ"].entries()) {
    const card = cards.nth(i);
    await expect(card.getByRole("heading")).toHaveText(new RegExp(`^${label}\\d+本$`));
    await expect(card.getByText("ミス率")).toBeVisible();
    await expect(card.getByText(/結果を数えた|出せません|この条件の打球はありません/).first()).toBeVisible();
  }
  // Unknown strokes and centre volleys are counted but kept out of the five; shots without a pair count for neither pair.
  await expect(page.getByText(/種類がわからない\d+本とセンターボレー\d+本は、種類ごとの母数に入れていません。/)).toBeVisible();
  await expect(page.getByText(/打ったペアがわからない[1-9]\d*本は、どちらのペアにも入れていません。/)).toBeVisible();
  // Beyond the legend, the cards and the zone split of the two pairs use all four kinds.
  const seen = new Set<string>();
  for (const pair of [0, 1]) {
    if (pair === 1) {
      await page.getByRole("radiogroup", { name: "打ったペア" }).getByRole("radio").nth(1).click();
      await expect(page).toHaveURL(/side=B/);
    }
    for (const label of KIND_LABELS) if ((await page.getByText(label, { exact: true }).count()) > 1) seen.add(label);
  }
  expect([...seen].sort()).toEqual([...KIND_LABELS].sort());
  // Ground strokes are never hit at the net in the demo: that zone shows a dash, not a zero.
  await page.getByRole("radiogroup", { name: "種類を切り替える" }).getByRole("radio", { name: "バック", exact: true }).click();
  await expect(page).toHaveURL(/stroke=backhand/);
  await expect(page.getByRole("heading", { name: "バックを詳しく見る" })).toBeVisible();
  const netFront = page.getByRole("listitem").filter({ hasText: /^ネット前0本/ });
  await expect(netFront.getByText("—")).toBeVisible();
  await expect(netFront.getByText("出せません")).toBeVisible();
  // Every listed shot says whether a person confirmed its result, and on what it rests.
  const items = page.getByRole("region", { name: "バックを詳しく見る" }).getByRole("list", { name: "打球の一覧" }).getByRole("listitem");
  await expect(items.first()).toBeVisible();
  for (const item of await items.all()) {
    await expect(item.getByText(/^(人が確認|参考|判定なし)$/)).toHaveCount(1);
    await expect(item.getByText(/^(判定: |結果不明の理由: )/)).toHaveCount(1);
  }
  await page.screenshot({ path: info.outputPath(`${info.project.name}-strokes-backhand.png`), fullPage: true });
  expect(errors).toEqual([]);
});

test("a shot in the stroke list opens its point with the shot selected", async ({ page }) => {
  await page.goto("/matches/demo-001/strokes?stroke=backhand&result=miss");
  await expect(page.getByRole("radio", { name: /^ミス\s*\d+$/ })).toHaveAttribute("aria-checked", "true");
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
  const court = page.getByRole("radiogroup", { name: "打った場所のエリア" });
  await expect(court.getByRole("radio")).toHaveCount(5);
  await expect(court.getByRole("radio", { checked: true })).toHaveAccessibleName(/^ベースライン、\d+本$/);
  await expect(page.getByRole("heading", { name: /^ベースライン付近から打ったショット\d+本$/ })).toBeVisible();

  // Click the band at its outer edge, away from the shot marks drawn over it.
  const netFront = court.getByRole("radio", { name: /^ネット前、/ });
  const box = await netFront.boundingBox();
  if (!box) throw new Error("the net-front band is not drawn");
  await netFront.click({ position: { x: 6, y: box.height / 2 } });
  await expect(page).toHaveURL(/zone=net_front/);
  await expect(page.getByRole("heading", { name: /^ネット前から打ったショット\d+本$/ })).toBeVisible();
  await expect(page.getByRole("radiogroup", { name: "エリアを選ぶ" }).getByRole("radio", { checked: true })).toContainText("ネット前");

  // Arrow keys move along the zones of the court.
  await court.getByRole("radio", { checked: true }).focus();
  await page.keyboard.press("ArrowDown");
  await expect(page).toHaveURL(/zone=service_line/);
  await expect(court.getByRole("radio", { name: /^サービスライン、/ })).toBeFocused();

  await page.getByRole("radiogroup", { name: "エリアを選ぶ" }).getByRole("radio", { name: /中間/ }).click();
  await expect(page).toHaveURL(/zone=midcourt/);
  await expect(page.getByText(/エリアがわからない\d+本はどのエリアにも入れていません。/)).toBeVisible();
  // Every zone row states its count and the kind of its miss rate.
  const legend = page.getByText("数字の見方:").locator("..");
  for (const label of KIND_LABELS) await expect(legend.getByText(label, { exact: true })).toBeVisible();
  const zoneRows = page.getByRole("radiogroup", { name: "エリアを選ぶ" }).getByRole("radio");
  await expect(zoneRows).toHaveCount(5);
  for (const row of await zoneRows.all()) {
    await expect(row).toContainText(/\d+本/);
    await expect(row.getByText(new RegExp(`^(${KIND_LABELS.join("|")})$`))).toHaveCount(1);
  }
  await page.screenshot({ path: info.outputPath(`${info.project.name}-zones-midcourt.png`), fullPage: true });
  expect(errors).toEqual([]);
});
