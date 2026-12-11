import { test, expect } from "@playwright/test";
import { promises as fs } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { citationFixtureRoot, fixtureIds } from "../citation-fixture";

const mixed = "search-fixture-mixed-depth2";
const comparison = "search-fixture-comparison-depth2";
const detail = (page: import("@playwright/test").Page) =>
  page.getByRole("complementary", { name: "引用論文の詳細" });

test("complete and interrupted searches coexist and unfinished identification remains visible outside counts", async ({
  page,
}) => {
  await page.goto("/?view=papers");
  await expect(page.locator(".citation-search-card")).toHaveCount(5);
  await page
    .locator(".citation-search-card")
    .filter({ hasText: "search-fixture-pending-identification" })
    .click();
  const state = page.getByRole("region", { name: "探索の状態" });
  await expect(state).toContainText("探索中断");
  await expect(state).toContainText("Paper processing incomplete");
  await expect(page.locator(".citation-header")).toContainText("展開 0 論文");
  const waiting = page.getByRole("region", { name: "照会未完了の論文" });
  await expect(waiting).toContainText("照会待ち");
  await expect(waiting).toContainText("一意性未確認");
  await page
    .getByLabel("引用の役割", { exact: true })
    .selectOption("benchmark");
  await expect(waiting).toContainText("照会待ち");
  await waiting.getByRole("button", { name: "Fixture P", exact: true }).click();
  await detail(page)
    .getByText("照会に使う情報", { exact: true })
    .first()
    .click();
  await expect(
    detail(page).getByText("A Pending Target", { exact: true }),
  ).toBeVisible();
  await page.keyboard.press("Escape");
  await page
    .getByRole("button", { name: "役割別ランキング", exact: true })
    .click();
  await expect(page.locator(".citation-rankings tbody tr")).toHaveCount(0);
  await page
    .getByLabel("保存済み探索", { exact: true })
    .selectOption("search-fixture-interrupted-depth2");
  await expect(state).toContainText("agy:cli_error");
  await page
    .getByLabel("引用の役割", { exact: true })
    .selectOption("comparison");
  await page.locator(".citation-relations summary").click();
  await expect(page.locator(".citation-relations article")).toHaveCount(3);
  await expect(
    page.getByRole("region", { name: "探索の問題箇所" }),
  ).toContainText("問題箇所 (2)");
  await page.getByLabel("保存済み探索", { exact: true }).selectOption(mixed);
  await expect(state).toContainText("探索完了");
  await expect(
    page.getByRole("alert", { name: "引用探索のエラー" }),
  ).toHaveCount(0);
});

test("Papers opens a converging map, filters roles and links ranking counts to all evidence and registered Papers", async ({
  page,
}) => {
  const errors: string[] = [];
  page.on("pageerror", (e) => errors.push(e.message));
  await page.goto("/?view=papers");
  // Citation-only papers never appear as registered Papers cards.
  await expect(page.locator(".paper-card")).toHaveCount(1);
  await page
    .locator(".citation-search-card")
    .filter({ hasText: mixed })
    .click();
  await expect(page.locator(".citation-canvas .react-flow")).toBeVisible();
  await expect(
    page.getByRole("heading", { name: "起点: Fixture A", exact: true }),
  ).toBeVisible();
  await expect(
    page.locator(`.react-flow__node[data-id='${fixtureIds.D}']`),
  ).toHaveCount(1);
  await page.screenshot({ path: "assets/citation-map.png" });
  await page
    .getByLabel("引用の役割", { exact: true })
    .selectOption("comparison");
  await page.locator(".citation-relations summary").click();
  await expect(page.locator(".citation-relations article")).toHaveCount(4);
  const convergence = page.locator(".citation-relations article").filter({
    has: page.getByRole("button", { name: "Fixture D", exact: true }),
  });
  await expect(convergence).toHaveCount(2);
  await expect(convergence.filter({ hasText: "Fixture B" })).toHaveCount(1);
  await expect(convergence.filter({ hasText: "Fixture C" })).toHaveCount(1);
  await page.screenshot({ path: "assets/citation-filter.png" });
  await page
    .getByRole("button", { name: "役割別ランキング", exact: true })
    .click();
  const ranking = page.getByRole("region", { name: "比較対象ランキング" });
  await expect(
    ranking.getByRole("button", { name: "Fixture D の比較対象 2件の根拠" }),
  ).toBeVisible();
  await expect(
    ranking.getByRole("button", { name: "Fixture B の比較対象 1件の根拠" }),
  ).toBeVisible();
  await page.screenshot({ path: "assets/citation-ranking.png" });
  await ranking
    .getByRole("button", { name: "Fixture D の比較対象 2件の根拠" })
    .click();
  await expect(detail(page)).toContainText("引用元 2 論文");
  await expect(detail(page)).toContainText("Fixture B uses D for comparison.");
  await expect(detail(page)).toContainText(
    "Fixture C uses D for comparison, foundation.",
  );
  await expect(detail(page)).toContainText("Section 3, paragraph 1; Table 1");
  await expect(detail(page)).toContainText("doi10.5555/fixture-d");
  await page.setViewportSize({ width: 1440, height: 1800 });
  await page.screenshot({ path: "assets/citation-evidence.png" });
  await page.setViewportSize({ width: 1440, height: 1000 });
  await expect(page).toHaveURL(new RegExp(`citationPaper=${fixtureIds.D}`));
  await page.reload();
  await expect(page.getByLabel("保存済み探索", { exact: true })).toHaveValue(
    mixed,
  );
  await expect(page.getByLabel("引用の役割", { exact: true })).toHaveValue(
    "comparison",
  );
  await expect(detail(page)).toContainText("引用元 2 論文");
  await detail(page).getByRole("button", { name: "Papersの詳細へ" }).click();
  await expect(page.locator(".paper-detail .reading-status-badge")).toHaveText("読了");
  await expect(page.locator(".paper-detail").getByRole("heading", { name: "採録理由" })).toHaveCount(0);
  await expect(page.locator(".paper-detail")).toContainText(
    "Registered Fixture D",
  );
  await expect(page).toHaveURL(/paper=paper-2024-fixture-d/);
  expect(errors).toEqual([]);
});

test("scope and issues stay explicit across search changes, keyboard, mobile and history", async ({
  page,
}) => {
  await page.goto(`/?citationSearch=${comparison}&citationRole=foundation`);
  // C is visible as A's foundation reference; its cached outgoing edge is out of scope.
  await page.locator(".citation-relations summary").click();
  await expect(page.locator(".citation-relations article")).toHaveCount(2);
  await page
    .getByRole("button", { name: "役割別ランキング", exact: true })
    .click();
  await expect(
    page.getByRole("button", {
      name: "Fixture D の基盤アーキテクチャ・モデル",
      exact: false,
    }),
  ).toHaveCount(0);
  const issues = page.getByRole("region", { name: "探索の問題箇所" });
  await expect(issues).toContainText("取得失敗");
  await expect(issues).toContainText("未同定");
  await expect(issues).toContainText("判定不能");
  await expect(issues).toContainText("HTTP 403");
  await page.getByLabel("保存済み探索", { exact: true }).selectOption(mixed);
  await page
    .getByLabel("引用の役割", { exact: true })
    .selectOption("comparison");
  const d = page.getByRole("button", {
    name: "Fixture D の引用詳細",
    exact: true,
  });
  await d.focus();
  await page.keyboard.press("Enter");
  await expect(
    detail(page).getByRole("heading", { name: "Fixture D", exact: true }),
  ).toBeFocused();
  await page.keyboard.press("Escape");
  await expect(detail(page)).toHaveCount(0);
  await expect(d).toBeFocused();
  await page.setViewportSize({ width: 390, height: 844 });
  await d.click();
  await expect(detail(page)).toBeVisible();
  expect(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= innerWidth,
    ),
  ).toBeTruthy();
  await page.screenshot({
    path: "/tmp/citation-map-webui/mobile.png",
    fullPage: true,
  });
  const saved = page.url();
  await page.evaluate(() => {
    history.pushState(null, "", "?view=papers");
    dispatchEvent(new PopStateEvent("popstate"));
  });
  await expect(page.locator(".paper-card")).toHaveCount(1);
  await page.goBack();
  await expect(page).toHaveURL(saved);
  await expect(detail(page)).toContainText("引用元 2 論文");
});

test("missing or empty storage displays no searches; malformed and conflicting documents display errors", async ({
  page,
}) => {
  const citationDir = path.join(citationFixtureRoot, "citation_map");
  const savedDir = path.join(citationFixtureRoot, "citation_map-saved");
  await fs.rename(citationDir, savedDir);
  try {
    await page.goto("/?view=papers");
    await expect(
      page.getByText("探索なし — 保存された引用探索はありません。"),
    ).toBeVisible();
    await fs.mkdir(citationDir);
    await page.reload();
    await expect(
      page.getByText("探索なし — 保存された引用探索はありません。"),
    ).toBeVisible();
    await fs.mkdir(path.join(citationDir, "papers"));
    await fs.writeFile(
      path.join(citationDir, "papers", "cite-0000000000000000.md"),
      "---\nschema_version: 999\n---\n",
    );
    await page.reload();
    await expect(
      page.getByRole("alert", { name: "引用文書のエラー" }),
    ).toContainText("schema_version");
    await expect(
      page.getByRole("alert", { name: "引用文書のエラー" }),
    ).toContainText("cite-0000000000000000.md");
    await expect(page.getByText("探索なし", { exact: false })).toHaveCount(0);
  } finally {
    await fs.rm(citationDir, { recursive: true, force: true });
    await fs.rename(savedDir, citationDir);
  }
  const paperPath = path.join(
    citationFixtureRoot,
    "reading_library",
    "papers",
    "paper-2024-fixture-d.md",
  );
  const raw = await fs.readFile(paperPath, "utf8");
  try {
    // A matching DOI with a conflicting second namespace is an error, even for one candidate.
    await fs.writeFile(
      paperPath,
      raw.replace(
        "doi: 10.5555/fixture-d",
        "doi: 10.5555/fixture-b\n  arxiv: '2401.99999'",
      ),
    );
    await page.reload();
    await expect(
      page.getByRole("alert", { name: "引用文書のエラー" }),
    ).toContainText("conflicting external IDs");
    await expect(
      page.getByRole("alert", { name: "引用文書のエラー" }),
    ).toContainText(`citation_map/papers/${fixtureIds.B}.md`);
    await expect(page.locator(".citation-search-card")).toHaveCount(1);
    await page.locator(".citation-search-card").click();
    await expect(
      page.getByRole("region", { name: "探索の状態" }),
    ).toContainText("探索中断");
    await expect(
      page.getByRole("alert", { name: "引用探索のエラー" }),
    ).toHaveCount(0);
  } finally {
    await fs.writeFile(paperPath, raw);
  }
  const searchPath = path.join(citationDir, "searches", `${mixed}.md`);
  const sourcePath = path.join(citationDir, "papers", `${fixtureIds.A}.md`);
  const searchRaw = await fs.readFile(searchPath, "utf8");
  const sourceRaw = await fs.readFile(sourcePath, "utf8");
  try {
    await fs.writeFile(
      searchPath,
      searchRaw.replace(
        /created_at:[^\r\n]*/,
        "created_at: '2026-11-14T22:00:00+0900'",
      ),
    );
    await page.goto(`/?citationSearch=${mixed}`);
    await expect(page.getByLabel("保存済み探索", { exact: true })).toHaveValue(
      mixed,
    );
    await expect(page.locator(".citation-header")).toContainText(
      "2026-11-14T22:00:00+0900",
    );
    await fs.writeFile(
      sourcePath,
      sourceRaw.replace(
        "source: https://example.org/fixture-a",
        "source: https:example.org/paper",
      ),
    );
    await page.reload();
    await expect(
      page.getByRole("alert", { name: "引用探索のエラー" }),
    ).toContainText("absolute HTTP(S)");
  } finally {
    await fs.writeFile(searchPath, searchRaw);
    await fs.writeFile(sourcePath, sourceRaw);
  }
  await page.goto("/?citationSearch=search-missing");
  await expect(
    page.getByRole("alert", { name: "引用探索のエラー" }),
  ).toContainText("指定された探索が見つかりません");
});

test("healthy direct URLs preserve maps, ranking counts and Papers links beside an invalid search", async ({
  page,
}) => {
  const badId = "search-invalid-status";
  const file = path.join(
    citationFixtureRoot,
    "citation_map",
    "searches",
    `${badId}.md`,
  );
  const source = await fs.readFile(
    path.join(citationFixtureRoot, "citation_map", "searches", `${mixed}.md`),
    "utf8",
  );
  const errors: string[] = [];
  page.on("pageerror", (error) => errors.push(error.message));
  await fs.writeFile(
    file,
    source
      .replaceAll(mixed, badId)
      .replace("schema_version: 1", "status: invalid\nschema_version: 1"),
  );
  try {
    await page.goto(`/?citationSearch=${mixed}&citationRole=comparison`);
    const warning = page.getByRole("alert", { name: "引用文書のエラー" });
    await expect(warning).toContainText(`${badId}.md`);
    await expect(warning).toContainText("search status");
    await expect(
      page.locator(`.react-flow__node[data-id='${fixtureIds.D}']`),
    ).toHaveCount(1);
    await expect(
      page.getByRole("alert", { name: "引用探索のエラー" }),
    ).toHaveCount(0);
    await page
      .getByRole("button", { name: "役割別ランキング", exact: true })
      .click();
    const ranking = page.getByRole("region", { name: "比較対象ランキング" });
    await expect(ranking.locator("tbody tr")).toHaveCount(3);
    await page.setViewportSize({ width: 1600, height: 1400 });
    await warning.scrollIntoViewIfNeeded();
    await page.screenshot({ path: "assets/citation-errors.png" });
    await ranking
      .getByRole("button", { name: "Fixture D の比較対象 2件の根拠" })
      .click();
    await expect(detail(page)).toContainText("引用元 2 論文");
    await expect(detail(page)).toContainText("Fixture B");
    await expect(detail(page)).toContainText("Fixture C");
    await detail(page).getByRole("button", { name: "Papersの詳細へ" }).click();
    await expect(page.locator(".paper-detail")).toContainText(
      "Registered Fixture D",
    );
    await page.goto(`/?citationSearch=${badId}&citationView=ranking`);
    await expect(
      page.getByRole("alert", { name: "引用探索のエラー" }),
    ).toContainText(`${badId}.md`);
    await expect(
      page.getByRole("alert", { name: "引用探索のエラー" }),
    ).toContainText("search status");
    await expect(page.locator(".citation-search-card")).toHaveCount(5);
    await page
      .locator(".citation-search-card")
      .filter({ hasText: mixed })
      .click();
    await expect(page.locator(".citation-canvas .react-flow")).toBeVisible();
    expect(errors).toEqual([]);
  } finally {
    await fs.rm(file, { force: true });
  }
});

test("WASB remains viewable with unchanged counts while another search is invalid", async ({
  page,
}) => {
  const real = fileURLToPath(
    new URL("../../../citation_map/", import.meta.url),
  );
  const target = path.join(citationFixtureRoot, "citation_map");
  const added: string[] = [];
  const badId = "search-invalid-wasb-neighbor";
  try {
    // Mutate only the isolated browser fixture, never the real knowledge store.
    for (const kind of ["papers", "searches"])
      for (const name of await fs.readdir(path.join(real, kind))) {
        const file = path.join(target, kind, name);
        await fs.copyFile(
          path.join(real, kind, name),
          file,
          fs.constants.COPYFILE_EXCL,
        );
        added.push(file);
      }
    const file = path.join(target, "searches", `${badId}.md`);
    added.push(file);
    const raw = await fs.readFile(
      path.join(real, "searches", "search-wasb-comparison-depth2.md"),
      "utf8",
    );
    await fs.writeFile(
      file,
      raw
        .replaceAll("search-wasb-comparison-depth2", badId)
        .replace("schema_version: 1", "status: invalid\nschema_version: 1"),
    );
    await page.goto(
      "/?citationSearch=search-wasb-comparison-depth2&citationRole=comparison",
    );
    await expect(
      page.getByRole("alert", { name: "引用文書のエラー" }),
    ).toContainText(`${badId}.md`);
    await expect(
      page.locator(".react-flow__node[data-id='cite-baef928f0aefd5a6']"),
    ).toHaveCount(1);
    await expect(
      page.getByRole("alert", { name: "引用探索のエラー" }),
    ).toHaveCount(0);
    await page
      .getByRole("button", { name: "役割別ランキング", exact: true })
      .click();
    const ranking = page.getByRole("region", { name: "比較対象ランキング" });
    await expect(ranking.locator("tbody tr")).toHaveCount(10);
    await expect(
      ranking.locator(".citation-count").filter({ hasText: /^2 件/ }),
    ).toHaveCount(3);
    await page.reload();
    await expect(ranking.locator("tbody tr")).toHaveCount(10);
    await ranking.locator(".citation-count").first().click();
    await expect(detail(page)).toContainText("判断理由");
    await expect(detail(page)).toContainText("根拠の位置");
  } finally {
    await Promise.all(added.map((file) => fs.rm(file, { force: true })));
  }
});

const sizes = [
  { width: 1440, height: 900 },
  { width: 1280, height: 720 },
  { width: 390, height: 844 },
];
const noHorizontalScroll = async (page: import("@playwright/test").Page) =>
  expect(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= innerWidth,
    ),
  ).toBeTruthy();
const scrollTop = (page: import("@playwright/test").Page) =>
  page.evaluate(() => {
    const box = document.querySelector(".citation-explorer")!;
    return getComputedStyle(box).overflowY === "visible"
      ? scrollY
      : box.scrollTop;
  });
// A detail opened by loading a link is shown, but neither focus nor the
// page position moves to it.
const expectLoadedWithoutFocus = async (
  page: import("@playwright/test").Page,
) => {
  await expect(detail(page)).toBeVisible();
  expect(
    await page.evaluate(() => document.activeElement === document.body),
  ).toBeTruthy();
  expect(
    await page.evaluate(
      () =>
        window.scrollY +
        document.querySelector(".citation-explorer")!.scrollTop,
    ),
  ).toBe(0);
};

test("the narrow-screen detail is a keyboard drawer that returns focus and scroll position", async ({
  page,
}) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto(`/?citationSearch=${mixed}&citationRole=comparison`);
  const d = page.getByRole("button", {
    name: "Fixture D の引用詳細",
    exact: true,
  });
  await d.scrollIntoViewIfNeeded();
  await d.focus();
  const before = await scrollTop(page);
  await page.keyboard.press("Enter");
  const panel = detail(page);
  await expect(
    panel.getByRole("heading", { name: "Fixture D", exact: true }),
  ).toBeFocused();
  expect(await panel.evaluate((el) => getComputedStyle(el).position)).toBe(
    "fixed",
  );
  // A bottom sheet inside the screen once its entry transition ends.
  await expect
    .poll(async () => {
      const box = (await panel.boundingBox())!;
      return [
        box.x >= 0,
        box.x + box.width <= 391,
        box.y >= 0,
        box.y + box.height <= 845,
      ];
    })
    .toEqual([true, true, true, true]);
  await expect(
    panel.getByRole("button", { name: "閉じる (Esc)" }),
  ).toBeInViewport();
  // Tab and Shift+Tab stay inside the drawer.
  const inside = () =>
    panel.evaluate((el) => el.contains(document.activeElement));
  for (let i = 0; i < 12; i++) {
    await page.keyboard.press("Tab");
    expect(await inside()).toBeTruthy();
  }
  for (let i = 0; i < 4; i++) {
    await page.keyboard.press("Shift+Tab");
    expect(await inside()).toBeTruthy();
  }
  await noHorizontalScroll(page);
  await page.keyboard.press("Escape");
  await expect(panel).toHaveCount(0);
  await expect(d).toBeFocused();
  expect(Math.abs((await scrollTop(page)) - before)).toBeLessThanOrEqual(2);
  // The close button and the backdrop close it the same way.
  await page.keyboard.press("Enter");
  await panel.getByRole("button", { name: "閉じる (Esc)" }).click();
  await expect(panel).toHaveCount(0);
  await expect(d).toBeFocused();
  await page.keyboard.press("Enter");
  await page.locator(".citation-detail-backdrop").click({
    position: { x: 20, y: 20 },
  });
  await expect(panel).toHaveCount(0);
  await expect(d).toBeFocused();
  expect(Math.abs((await scrollTop(page)) - before)).toBeLessThanOrEqual(2);
});

test("the wide-screen detail opens beside the selection and closing keeps the opener in place", async ({
  page,
}) => {
  await page.setViewportSize({ width: 1440, height: 900 });
  await page.goto(`/?citationSearch=${mixed}`);
  const issues = page.getByRole("region", { name: "探索の問題箇所" });
  const opener = issues.locator(".related-link").last();
  await opener.scrollIntoViewIfNeeded();
  await opener.focus();
  const top = (await opener.boundingBox())!.y;
  await page.keyboard.press("Enter");
  const panel = detail(page);
  await expect(panel).toBeVisible();
  expect(await panel.evaluate((el) => getComputedStyle(el).position)).toBe(
    "sticky",
  );
  // Beside the results and visible where the selection was made.
  const results = (await page.locator(".citation-results").boundingBox())!;
  const box = (await panel.boundingBox())!;
  expect(box.x).toBeGreaterThanOrEqual(results.x + results.width);
  await expect(panel.locator("h3")).toBeInViewport();
  // The opener stays at the same screen position across open and close.
  expect(Math.abs((await opener.boundingBox())!.y - top)).toBeLessThanOrEqual(
    2,
  );
  await page.keyboard.press("Escape");
  await expect(panel).toHaveCount(0);
  await expect(opener).toBeFocused();
  expect(Math.abs((await opener.boundingBox())!.y - top)).toBeLessThanOrEqual(
    2,
  );
});

test("map height, issue state and detail stay usable at three sizes", async ({
  page,
}) => {
  for (const size of sizes) {
    await page.setViewportSize(size);
    await page.goto(`/?citationSearch=${mixed}`);
    const canvas = page.locator(".citation-canvas");
    await expect(canvas.locator(".react-flow__node").first()).toBeVisible();
    const expected = Math.min(
      size.width <= 700 ? 520 : 600,
      Math.max(320, size.height * 0.6),
    );
    expect(
      Math.abs((await canvas.boundingBox())!.height - expected),
    ).toBeLessThanOrEqual(1);
    // A small search draws everything and says so.
    await expect(
      page.getByRole("status", { name: "地図の表示範囲" }),
    ).toContainText("すべての関係を表示中");
    await expect(page.locator(".citation-scope-panel")).toHaveCount(0);
    const health = page.getByRole("group", { name: "問題と照会の状態" });
    const issueCount = await page.locator("#citation-issues h3").textContent();
    const n = Number(issueCount!.match(/\((\d+)\)/)![1]);
    await expect(health).toContainText(`問題箇所 ${n}`);
    const text = await health.textContent();
    for (const role of ["comparison", "benchmark", ""]) {
      await page.getByLabel("引用の役割", { exact: true }).selectOption(role);
      await expect(health).toHaveText(text!);
      await expect(page.locator("#citation-issues h3")).toHaveText(issueCount!);
    }
    // Few issues: every group is open with its evidence.
    const issues = page.getByRole("region", { name: "探索の問題箇所" });
    await expect(issues.locator("details.citation-issue-group")).toHaveCount(
      await issues.locator("details.citation-issue-group[open]").count(),
    );
    await expect(issues).toContainText("判断理由");
    await expect(issues).toContainText("根拠の位置");
    await issues.getByRole("button", { name: "問題種別ごと" }).click();
    await expect(issues.locator(".citation-issue")).toHaveCount(n);
    await page
      .getByRole("button", { name: "Fixture D の引用詳細", exact: true })
      .click();
    const panel = detail(page);
    await expect(panel).toBeVisible();
    await expect(
      panel.getByRole("button", { name: "閉じる (Esc)" }),
    ).toBeInViewport();
    await noHorizontalScroll(page);
    await panel.getByRole("button", { name: "閉じる (Esc)" }).click();
    await expect(panel).toHaveCount(0);
    await noHorizontalScroll(page);
  }
});

test("direct links with all four citation parameters open the same screen", async ({
  page,
}) => {
  const url = `/?citationSearch=${mixed}&citationRole=comparison&citationPaper=${fixtureIds.D}&citationView=ranking`;
  const check = async () => {
    await expect(page.getByLabel("保存済み探索", { exact: true })).toHaveValue(
      mixed,
    );
    await expect(page.getByLabel("引用の役割", { exact: true })).toHaveValue(
      "comparison",
    );
    await expect(
      page.getByRole("button", { name: "役割別ランキング", exact: true }),
    ).toHaveAttribute("aria-pressed", "true");
    await expect(
      page.getByRole("region", { name: "比較対象ランキング" }),
    ).toBeVisible();
    await expect(
      page.getByRole("button", { name: /^比較対象 \d+ 関係$/ }),
    ).toHaveAttribute("aria-pressed", "true");
    await expect(detail(page)).toContainText("引用元 2 論文");
  };
  await page.goto(url);
  await page.waitForLoadState("networkidle");
  await check();
  await expectLoadedWithoutFocus(page);
  await page.reload();
  await page.waitForLoadState("networkidle");
  await check();
  await expectLoadedWithoutFocus(page);
  // The same state reached through the UI writes the same parameters.
  await page.goto(`/?citationSearch=${mixed}`);
  await page.getByRole("button", { name: /^比較対象 \d+ 関係$/ }).click();
  await page
    .getByRole("button", { name: "役割別ランキング", exact: true })
    .click();
  await page
    .getByRole("button", { name: "Fixture D の比較対象 2件の根拠" })
    .click();
  await check();
  const params = (href: string) =>
    Object.fromEntries(new URL(href, "http://x").searchParams);
  // The UI also names the tab; the four citation parameters are identical.
  const { view, ...citation } = params(page.url());
  expect(view).toBe("citations");
  expect(citation).toEqual(params(url));
  // The map view with a selection marks the node.
  await page.goto(
    `/?citationSearch=${mixed}&citationRole=comparison&citationPaper=${fixtureIds.D}`,
  );
  await expect(
    page.locator(`.react-flow__node[data-id='${fixtureIds.D}']`),
  ).toHaveClass(/selected/);
  await expect(detail(page)).toContainText("引用元 2 論文");
  await expectLoadedWithoutFocus(page);
  // Closing a detail the link opened restores nothing: focus and scroll
  // stay where they are.
  const panel = detail(page);
  await panel.getByRole("button", { name: "閉じる (Esc)" }).click();
  await expect(panel).toHaveCount(0);
  expect(
    await page.evaluate(() => document.activeElement === document.body),
  ).toBeTruthy();
  expect(await scrollTop(page)).toBe(0);
  // Opened by a click, focus moves to the heading and returns on close.
  const node = page.getByRole("button", {
    name: "Fixture D の引用詳細",
    exact: true,
  });
  await node.click();
  await expect(
    panel.getByRole("heading", { name: "Fixture D", exact: true }),
  ).toBeFocused();
  await panel.getByRole("button", { name: "閉じる (Esc)" }).click();
  await expect(panel).toHaveCount(0);
  await expect(node).toBeFocused();
});

test("a narrow-screen drawer opened by a link leaves focus alone until the user enters it", async ({
  page,
}) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto(`/?citationSearch=${mixed}&citationPaper=${fixtureIds.D}`);
  await page.waitForLoadState("networkidle");
  const panel = detail(page);
  await expect(
    page.locator(`.react-flow__node[data-id='${fixtureIds.D}']`),
  ).toHaveClass(/selected/);
  expect(await panel.evaluate((el) => getComputedStyle(el).position)).toBe(
    "fixed",
  );
  await expectLoadedWithoutFocus(page);
  // The first Tab enters the drawer covering the page; from then on the
  // drawer keeps focus.
  const inside = () =>
    panel.evaluate((el) => el.contains(document.activeElement));
  await page.keyboard.press("Tab");
  expect(await inside()).toBeTruthy();
  for (let i = 0; i < 8; i++) {
    await page.keyboard.press("Tab");
    expect(await inside()).toBeTruthy();
  }
  for (let i = 0; i < 4; i++) {
    await page.keyboard.press("Shift+Tab");
    expect(await inside()).toBeTruthy();
  }
  // Escape closes it without moving focus or the page to an opener.
  await page.keyboard.press("Escape");
  await expect(panel).toHaveCount(0);
  expect(
    await page.evaluate(() => document.activeElement === document.body),
  ).toBeTruthy();
  expect(await scrollTop(page)).toBe(0);
  await noHorizontalScroll(page);
});

test("the map enlarges on request and Escape closes the detail before the enlarged map", async ({
  page,
}) => {
  await page.setViewportSize({ width: 1280, height: 720 });
  await page.goto(`/?citationSearch=${mixed}`);
  const frame = page.locator(".citation-map-frame");
  await page.getByRole("button", { name: "拡大表示", exact: true }).click();
  expect(await frame.boundingBox()).toEqual({
    x: 0,
    y: 0,
    width: 1280,
    height: 720,
  });
  await page
    .getByRole("button", { name: "Fixture D の引用詳細", exact: true })
    .click();
  const panel = detail(page);
  await expect(panel).toBeVisible();
  // Over the enlarged map the detail is a drawer.
  expect(await panel.evaluate((el) => getComputedStyle(el).position)).toBe(
    "fixed",
  );
  await expect(
    panel.getByRole("button", { name: "閉じる (Esc)" }),
  ).toBeInViewport();
  await page.keyboard.press("Escape");
  await expect(panel).toHaveCount(0);
  await expect(frame).toHaveClass(/expanded/);
  await page.keyboard.press("Escape");
  await expect(frame).not.toHaveClass(/expanded/);
  await page.getByRole("button", { name: "拡大表示", exact: true }).click();
  await page
    .getByRole("button", { name: "拡大表示を閉じる (Esc)", exact: true })
    .click();
  await expect(frame).not.toHaveClass(/expanded/);
});

test("each open from the results becomes the place focus returns to", async ({
  page,
}) => {
  await page.setViewportSize({ width: 1440, height: 900 });
  await page.goto(`/?citationSearch=${mixed}`);
  const panel = detail(page);
  const heading = panel.locator("h3").first();
  const nodeD = page.getByRole("button", {
    name: "Fixture D の引用詳細",
    exact: true,
  });
  await nodeD.click();
  await expect(
    panel.getByRole("heading", { name: "Fixture D", exact: true }),
  ).toBeFocused();
  // With the detail still open beside the results, open another paper from
  // the issue list. The event alone, without focusing the button, as browsers
  // that do not focus a pressed button deliver it.
  const issueLink = page
    .getByRole("region", { name: "探索の問題箇所" })
    .locator(".related-link")
    .filter({ hasNotText: /^Fixture D( \/|$)/ })
    .last();
  const issueTitle = (await issueLink.textContent())!.split(" / ")[0];
  await issueLink.scrollIntoViewIfNeeded();
  const top = (await issueLink.boundingBox())!.y;
  await issueLink.dispatchEvent("click");
  await expect(heading).toHaveText(issueTitle);
  await expect(heading).toBeFocused();
  await page.keyboard.press("Escape");
  await expect(panel).toHaveCount(0);
  await expect(issueLink).toBeFocused();
  expect(
    Math.abs((await issueLink.boundingBox())!.y - top),
  ).toBeLessThanOrEqual(2);
  // Moving to another paper inside the detail keeps the opener in the results.
  await nodeD.scrollIntoViewIfNeeded();
  await nodeD.click();
  await expect(heading).toHaveText("Fixture D");
  const citing = panel.locator(".citation-incoming .related-link").first();
  const citingTitle = (await citing.textContent())!.split(" → ")[0];
  await citing.click();
  await expect(heading).toHaveText(citingTitle);
  await expect(heading).toBeFocused();
  await page.keyboard.press("Escape");
  await expect(panel).toHaveCount(0);
  await expect(nodeD).toBeFocused();
});

test("the enlarged map keeps the keyboard inside and Escape leaves it even with an out-of-scope selection", async ({
  page,
}) => {
  await page.setViewportSize({ width: 1280, height: 720 });
  await page.goto(`/?citationSearch=${mixed}`);
  const frame = page.locator(".citation-map-frame");
  const roleSelect = page.getByLabel("引用の役割", { exact: true });
  const behind = () => roleSelect.evaluate((el) => !!el.closest("[inert]"));
  // Where focus is: inside the map frame or the detail over it, nowhere
  // (between the last and first element), or behind the enlarged map.
  const focusPlace = () =>
    page.evaluate(() => {
      const active = document.activeElement;
      if (!active || active === document.body) return "none";
      return active.closest(".citation-map-frame, .citation-detail")
        ? "inside"
        : "behind";
    });
  const walk = async (key: string, presses: number) => {
    let inside = 0;
    for (let i = 0; i < presses; i++) {
      await page.keyboard.press(key);
      const place = await focusPlace();
      expect(place).not.toBe("behind");
      if (place === "inside") inside++;
    }
    expect(inside).toBeGreaterThan(0);
  };
  expect(await behind()).toBeFalsy();
  await page.getByRole("button", { name: "拡大表示", exact: true }).click();
  await expect(frame).toHaveClass(/expanded/);
  expect(await behind()).toBeTruthy();
  // More presses than the frame has controls, so both ends are crossed.
  const controls = await frame
    .locator("button:not([disabled]), a[href]")
    .count();
  await walk("Tab", controls + 4);
  await walk("Shift+Tab", controls + 4);
  // A detail over the enlarged map stays usable and keeps the keyboard too.
  await page
    .getByRole("button", { name: "Fixture D の引用詳細", exact: true })
    .click();
  const panel = detail(page);
  await expect(panel).toBeVisible();
  await walk("Tab", 12);
  await panel.getByRole("button", { name: "閉じる (Esc)" }).click();
  await expect(panel).toHaveCount(0);
  await expect(
    page.getByRole("button", { name: "Fixture D の引用詳細", exact: true }),
  ).toBeFocused();
  await page.keyboard.press("Escape");
  await expect(frame).not.toHaveClass(/expanded/);
  await expect(page.locator("[inert]")).toHaveCount(0);

  // A selection outside the search shows an error and no detail, so Escape
  // goes to the enlarged map.
  await page.goto(
    `/?citationSearch=${mixed}&citationPaper=cite-0000000000000000`,
  );
  await expect(
    page.getByText("この探索の範囲に選択論文がありません"),
  ).toBeVisible();
  await expect(detail(page)).toHaveCount(0);
  await page.getByRole("button", { name: "拡大表示", exact: true }).click();
  await expect(frame).toHaveClass(/expanded/);
  await page.keyboard.press("Escape");
  await expect(frame).not.toHaveClass(/expanded/);
  await expect(page.locator("[inert]")).toHaveCount(0);
});
