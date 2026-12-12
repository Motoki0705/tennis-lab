import { expect, test } from "@playwright/test";
import matter from "gray-matter";
import { promises as fs } from "node:fs";
import path from "node:path";
import { prepareReadingFixture, rawNotePath, readingFixtureRoot, readingIds, readingTitles, saveRawNote } from "../reading-fixture";

test("Papers offers one-click access to unverified papers when the default list is empty", async ({ page }) => {
  try {
    await prepareReadingFixture({ allUnverified: true });
    await page.goto("/?view=papers");
    const list = page.getByRole("region", { name: "論文一覧" });
    const showUnverified = list.getByRole("button", { name: "未確認の論文を表示" });
    await expect(list.getByText("読了の論文はまだありません。未確認の論文が4件あります。")).toBeVisible();
    await expect(list.locator(".paper-card")).toHaveCount(0);
    await showUnverified.click();
    await expect(list.locator(".paper-card .reading-status-badge")).toHaveText(Array(4).fill("未確認"));
    await expect(page).toHaveURL((url) => url.searchParams.get("readingStatus") === "unverified");

    const states = page.getByRole("group", { name: "読書状態" });
    await states.getByRole("button", { name: /^読書状態 読了/ }).click();
    await expect(list.getByText("該当する論文がありません。")).toBeVisible();
    await expect(showUnverified).toHaveCount(0);

    await page.goto("/?view=papers&task=ball_detection");
    await expect(list.getByText("該当する論文がありません。")).toBeVisible();
    await expect(showUnverified).toHaveCount(0);
  } finally {
    await prepareReadingFixture();
  }
});

test("Papers lists reading dates newest first and narrows by state, adoption and note writer", async ({ page }, info) => {
  await page.goto("/?view=papers");
  const titles = page.locator(".paper-card h3");
  const dates = page.locator(".paper-card .paper-read-date");
  const states = page.getByRole("group", { name: "読書状態" });
  await expect(titles).toHaveText([readingTitles.newest, readingTitles.older, readingTitles.unknownDate]);
  await expect(dates).toHaveText(["読んだ日 2026-12-03", "読んだ日 2026-11-22", "読んだ日 不明"]);
  await expect(states.getByRole("button", { name: /^読書状態 読了/ })).toHaveAttribute("aria-pressed", "true");
  await states.getByRole("button", { name: /^読書状態 未確認/ }).click();
  await expect(titles).toHaveText([readingTitles.unverified]);
  await states.getByRole("button", { name: /^すべての読書状態/ }).click();
  const task = page.getByRole("combobox", { name: "採録タスク", exact: true });
  const writer = page.getByRole("combobox", { name: "メモの書き手", exact: true });
  await task.selectOption("ball_detection");
  await expect(titles).toHaveText([readingTitles.newest, readingTitles.unverified]);
  await writer.selectOption("user-edited");
  await expect(titles).toHaveText([readingTitles.newest]);
  await page.reload();
  await expect(writer).toHaveValue("user-edited");
  await expect(titles).toHaveText([readingTitles.newest]);

  await task.selectOption("");
  await writer.selectOption("ai");
  await expect(titles).toHaveText([readingTitles.newest, readingTitles.older]);
  await page.screenshot({ path: info.outputPath("papers-timeline.png") });
  await page.getByRole("button", { name: "条件をすべて解除", exact: true }).click();
  await expect(titles).toHaveText([readingTitles.newest, readingTitles.older, readingTitles.unknownDate]);
});

test("Papers reads notes in UTC order with three writers and reports a CLI rejection", async ({ page }, info) => {
  await saveRawNote();
  try {
    await page.setViewportSize({ width: 1440, height: 1220 });
    await page.goto(`/?paper=${readingIds.newest}`);
    const notes = page.getByRole("region", { name: "メモ", exact: true });
    await expect(notes.getByRole("listitem")).toHaveCount(3);
    await expect(notes.locator("time")).toHaveText([
      "2026-12-03 09:20:00 UTC",
      "2026-12-03 12:10:00 UTC",
      "2026-12-05 08:00:00 UTC",
    ]);
    await expect(notes.locator(".paper-writer")).toHaveText(["ユーザー", "AI が整えたユーザーのメモ", "AI の記述"]);
    await expect(notes.locator("strong")).toHaveText("速い打球");
    await expect(page.getByRole("region", { name: "研究の要点" }).locator(".paper-writer")).toHaveText("AI の記述");
    await page.getByRole("combobox", { name: "メモの書き手", exact: true }).selectOption("user");
    await expect(page.locator(".paper-card h3")).toHaveText([readingTitles.newest]);
    await page.screenshot({ path: info.outputPath("papers-notes.png") });

    await page.getByRole("textbox", { name: "検索", exact: true }).fill("固定カメラ");
    await page.getByRole("button", { name: "検索", exact: true }).click();
    await expect(page.getByRole("region", { name: "絞り込み" }).getByRole("alert")).toContainText("edited_by_ai");
    await expect(page.locator(".paper-card")).toHaveCount(0);
    await expect(notes.getByRole("listitem")).toHaveCount(3);
  } finally {
    await fs.rm(rawNotePath, { force: true });
  }
});

test("Papers follows both directions of paper relations and opens node detail outside the experiment scope", async ({ page }) => {
  await page.goto("/");
  await expect(page.locator(".experiment-row h3")).toHaveText([readingTitles.visibleNode]);
  await page.goto(`/?paper=${readingIds.newest}`);
  const detail = page.locator(".paper-detail");
  const relations = page.getByRole("region", { name: "関係", exact: true });
  await expect(relations.getByText("src/lib/nodes.ts", { exact: true })).toBeVisible();
  await expect(relations.getByRole("link", { name: "Issue #2520" })).toHaveAttribute(
    "href", "https://github.com/Motoki0705/tennis-lab/issues/2520",
  );
  await expect(relations.getByRole("link", { name: "PR #4417" })).toHaveAttribute(
    "href", "https://github.com/Motoki0705/tennis-lab/pull/4417",
  );
  await relations.getByRole("button", { name: readingTitles.node }).click();
  await expect(page.getByRole("complementary", { name: "実験の詳細" }).getByRole("heading", {
    name: readingTitles.node,
  })).toBeVisible();
  await page.keyboard.press("Escape");
  await relations.getByRole("button", { name: readingTitles.older }).click();
  await expect(detail.getByRole("heading", { level: 2 })).toHaveText(readingTitles.older);
  await expect(relations.getByText("関連元 · 比較")).toBeVisible();
  await expect(detail.getByRole("region", { name: "メモ", exact: true })).toContainText("欠測の長さごとに");
  await relations.getByRole("button", { name: readingTitles.newest }).click();
  await expect(detail.getByRole("heading", { level: 2 })).toBeFocused();
  await expect(page).toHaveURL((url) => url.searchParams.get("paper") === readingIds.newest);
  await page.setViewportSize({ width: 390, height: 844 });
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBeTruthy();
});

test("Papers uses the search-time reading status and date for an open card", async ({ page }) => {
  const file = path.join(readingFixtureRoot, "reading_library", "papers", `${readingIds.unverified}.md`);
  const original = await fs.readFile(file, "utf8");
  const readDate = "2026-12-11";
  await page.goto(`/?view=papers&readingStatus=unverified&paper=${readingIds.unverified}`);
  const card = page.locator(`.paper-card[data-paper-id="${readingIds.unverified}"]`);
  const detail = page.locator(".paper-detail");
  await expect(card.locator(".reading-status-badge")).toHaveText("未確認");
  await expect(detail.locator(".reading-status-badge")).toHaveText("未確認");

  try {
    const { content, data } = matter(original);
    await fs.writeFile(file, matter.stringify(content, {
      ...data,
      reading: [...data.reading, { status: "read", author: "user", date: readDate }],
    }));
    await page.getByText("読書日・関係で探す", { exact: true }).click();
    await page.getByLabel("読んだ日（開始）", { exact: true }).fill(readDate);
    await page.getByLabel("読んだ日（終了）", { exact: true }).fill(readDate);
    await page.getByRole("button", { name: "条件で検索", exact: true }).click();
    await page.getByRole("group", { name: "読書状態" }).getByRole("button", { name: /^読書状態 読了/ }).click();
    await expect(page.locator(".paper-card h3")).toHaveText([readingTitles.unverified]);
    for (const record of [card, detail]) {
      await expect(record.locator(".reading-status-badge")).toHaveText("読了");
      await expect(record.locator("time")).toHaveText(readDate);
    }
  } finally {
    await fs.writeFile(file, original);
  }
});

test("Papers can find a prior reading date and reverse-search a code or node relation", async ({ page }) => {
  await page.goto("/?view=papers");
  const titles = page.locator(".paper-card h3");
  await page.getByText("読書日・関係で探す", { exact: true }).click();
  const from = page.getByLabel("読んだ日（開始）", { exact: true });
  const to = page.getByLabel("読んだ日（終了）", { exact: true });
  const related = page.getByRole("textbox", { name: "関係", exact: true });
  const submit = page.getByRole("button", { name: "条件で検索", exact: true });
  await from.fill("2026-11-01");
  await to.fill("2026-11-20");
  await submit.click();
  await expect(titles).toHaveText([readingTitles.newest]);
  await from.fill("");
  await to.fill("");
  await related.fill(`node:${readingIds.node}`);
  await submit.click();
  await expect(titles).toHaveText([readingTitles.newest, readingTitles.older]);
  await related.fill("code:src/lib/nodes.ts");
  await submit.click();
  await expect(titles).toHaveText([readingTitles.newest]);
});

test("Papers opens on an overview of the library and its most recent notes", async ({ page }) => {
  await page.goto("/?view=papers");
  const stats = page.locator(".overview-stats");
  await expect(stats.locator("dt")).toHaveText(["論文", "読了", "未確認", "メモ", "関係"]);
  await expect(stats.locator("dd")).toHaveText(["4", "3", "1", "2", "5"]);
  const recent = page.getByRole("region", { name: "最近のメモ" });
  const notes = recent.getByRole("listitem");
  await expect(notes.locator(".paper-writer")).toHaveText(["AI の記述", "AI が整えたユーザーのメモ"]);
  // A note on two papers links both, in the order the note names them.
  await expect(notes.first().getByRole("button")).toHaveText([readingTitles.newest, readingTitles.older]);
  await notes.first().getByRole("button", { name: readingTitles.older }).click();
  await expect(page).toHaveURL((url) => url.searchParams.get("paper") === readingIds.older);
  await expect(page.locator(".paper-detail > h2")).toHaveText(readingTitles.older);
});
