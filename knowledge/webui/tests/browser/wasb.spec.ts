import { test, expect } from "@playwright/test";

test("saved WASB comparison depth2 opens a map and ranking", async ({
  page,
}) => {
  const errors: string[] = [];
  page.on("pageerror", (error) => errors.push(error.message));
  await page.setViewportSize({ width: 1600, height: 1800 });
  await page.goto(
    "/?citationSearch=search-wasb-comparison-depth2&citationRole=comparison",
  );
  await expect(page.getByLabel("保存済み探索", { exact: true })).toHaveValue(
    "search-wasb-comparison-depth2",
  );
  await expect(page.getByRole("region", { name: "探索の状態" })).toContainText(
    "探索完了",
  );
  await expect(
    page.locator(".react-flow__node[data-id='cite-baef928f0aefd5a6']"),
  ).toHaveCount(1);
  await expect(
    page.getByRole("alert", { name: "引用探索のエラー" }),
  ).toHaveCount(0);
  await expect
    .poll(() =>
      page.locator(".citation-canvas").evaluate((canvas) => {
        const bounds = canvas.getBoundingClientRect();
        return [...canvas.querySelectorAll(".react-flow__node")].every(
          (node) => {
            const rect = node.getBoundingClientRect();
            return (
              rect.left >= bounds.left &&
              rect.right <= bounds.right &&
              rect.top >= bounds.top &&
              rect.bottom <= bounds.bottom
            );
          },
        );
      }),
    )
    .toBeTruthy();
  await page.screenshot({ path: "assets/wasb-citation-map.png" });
  await page
    .getByRole("button", { name: "役割別ランキング", exact: true })
    .click();
  const ranking = page.getByRole("region", { name: "比較対象ランキング" });
  await expect(ranking.locator("tbody tr").first()).toBeVisible();
  await expect(ranking.locator("tbody tr")).toHaveCount(10);
  await expect(
    ranking.locator(".citation-count").filter({ hasText: /^2 件/ }),
  ).toHaveCount(3);
  await page.setViewportSize({ width: 1600, height: 1400 });
  await page.screenshot({ path: "assets/wasb-citation-ranking.png" });
  await ranking.locator(".citation-count").first().click();
  await expect(
    page.getByRole("complementary", { name: "引用論文の詳細" }),
  ).toContainText("判断理由");
  await expect(
    page.getByRole("complementary", { name: "引用論文の詳細" }),
  ).toContainText("根拠の位置");
  expect(errors).toEqual([]);
});

const wasb = "/?citationSearch=search-wasb-comparison-depth2";
const sizes = [
  { width: 1440, height: 900 },
  { width: 1280, height: 720 },
  { width: 390, height: 844 },
];
type Page = import("@playwright/test").Page;

/**
 * Drawn/total relations, identified papers and unidentified references from
 * the map's scope status.
 */
async function mapScope(page: Page) {
  const text = (await page
    .getByRole("status", { name: "地図の表示範囲" })
    .textContent())!;
  const rel = text.match(/関係\s*(\d+)\s*\/\s*(\d+)/)!;
  const pap = text.match(/論文\s*(\d+)\s*\/\s*(\d+)/)!;
  const unr = text.match(/未同定の参考文献\s*(\d+)\s*\/\s*(\d+)/);
  const omitted = text.match(/省略\s*(\d+)\s*関係/);
  return {
    shown: Number(rel[1]),
    total: Number(rel[2]),
    papers: Number(pap[1]),
    paperTotal: Number(pap[2]),
    unresolved: unr ? Number(unr[1]) : 0,
    unresolvedTotal: unr ? Number(unr[2]) : 0,
    omitted: omitted ? Number(omitted[1]) : 0,
  };
}
async function drawn(page: Page) {
  const nodes = ".citation-canvas .react-flow__node";
  return {
    edges: await page.locator(".citation-canvas .react-flow__edge").count(),
    papers: await page.locator(`${nodes}:not(.unresolved)`).count(),
    unresolved: await page.locator(`${nodes}.unresolved`).count(),
  };
}
/** The node is drawn completely inside the map canvas. */
function inCanvas(page: Page, id: string) {
  return page.locator(".citation-canvas").evaluate((canvas, nodeId) => {
    const node = canvas.querySelector(`.react-flow__node[data-id='${nodeId}']`);
    if (!node) return false;
    const b = canvas.getBoundingClientRect();
    const r = node.getBoundingClientRect();
    return (
      r.left >= b.left - 1 &&
      r.right <= b.right + 1 &&
      r.top >= b.top - 1 &&
      r.bottom <= b.bottom + 1
    );
  }, id);
}
async function noHorizontalScroll(page: Page) {
  expect(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= innerWidth,
    ),
  ).toBeTruthy();
}

test("map height follows the viewport and controls stay reachable at three sizes", async ({
  page,
}) => {
  for (const size of sizes) {
    await page.setViewportSize(size);
    await page.goto(wasb);
    const canvas = page.locator(".citation-canvas");
    await expect(canvas.locator(".react-flow__node").first()).toBeVisible();
    const expected = Math.min(
      size.width <= 700 ? 520 : 600,
      Math.max(320, size.height * 0.6),
    );
    const height = (await canvas.boundingBox())!.height;
    expect(Math.abs(height - expected)).toBeLessThanOrEqual(1);
    // The map frame (scope, tools, canvas) fits in one screen.
    const frame = page.locator(".citation-map-frame");
    await frame.scrollIntoViewIfNeeded();
    expect((await frame.boundingBox())!.height).toBeLessThanOrEqual(
      size.height,
    );
    const tools = page.getByRole("toolbar", { name: "地図の操作" });
    for (const button of await tools.getByRole("button").all()) {
      await button.scrollIntoViewIfNeeded();
      await expect(button).toBeVisible();
      const box = (await button.boundingBox())!;
      expect(box.x).toBeGreaterThanOrEqual(0);
      expect(box.x + box.width).toBeLessThanOrEqual(size.width);
    }
    await noHorizontalScroll(page);
    // Enlarging is explicit and returns with Escape.
    await tools.getByRole("button", { name: "拡大表示" }).click();
    const expanded = await frame.boundingBox();
    expect(expanded).toEqual({ x: 0, y: 0, ...size });
    expect((await canvas.boundingBox())!.height).toBeGreaterThan(height);
    await page.keyboard.press("Escape");
    await expect(frame).not.toHaveClass(/expanded/);
    expect(
      Math.abs((await canvas.boundingBox())!.height - expected),
    ).toBeLessThanOrEqual(1);
  }
});

test("a large all-role search goes from the skeleton to every relation", async ({
  page,
}) => {
  const errors: string[] = [];
  page.on("pageerror", (error) => errors.push(error.message));
  await page.setViewportSize({ width: 1440, height: 900 });
  await page.goto(wasb);
  await expect(
    page.locator(".citation-canvas .react-flow__node").first(),
  ).toBeVisible();
  const initial = await mapScope(page);
  // The premise: this search is larger than the initial map.
  expect(initial.shown).toBeLessThan(initial.total);
  expect(initial.omitted).toBe(initial.total - initial.shown);
  await expect
    .poll(() => drawn(page))
    .toEqual({
      edges: initial.shown,
      papers: initial.papers,
      unresolved: initial.unresolved,
    });
  await page.screenshot({ path: "assets/wasb-citation-overview.png" });
  // Map, overview and relation list count the same relations.
  await expect(page.locator(".citation-relations summary")).toContainText(
    `引用関係の一覧 (${initial.total})`,
  );
  await expect(
    page.getByRole("button", {
      name: `すべての役割 ${initial.total} 関係`,
      exact: true,
    }),
  ).toHaveAttribute("aria-pressed", "true");

  // "+n" on the root adds one step (6) of its own relations.
  const rootMore = page.locator(".react-flow__node.root .citation-node-more");
  const before = Number((await rootMore.textContent())!.slice(1));
  await rootMore.click();
  const added = Math.min(6, before);
  await expect
    .poll(async () => (await mapScope(page)).shown)
    .toBe(initial.shown + added);
  const more = await mapScope(page);
  if (before - added > 0)
    await expect(rootMore).toHaveText(`+${before - added}`);
  else await expect(rootMore).toHaveCount(0);
  await expect.poll(async () => (await drawn(page)).edges).toBe(more.shown);

  // Show everything, then return to the skeleton.
  await page
    .getByRole("button", { name: `全${initial.total}関係を地図に表示` })
    .click();
  await expect(
    page.getByRole("status", { name: "地図の表示範囲" }),
  ).toContainText("全関係を表示中");
  const all = await mapScope(page);
  // Identified papers and unidentified references are counted apart, and
  // every one of them is drawn.
  expect(all).toMatchObject({
    shown: initial.total,
    omitted: 0,
    papers: initial.paperTotal,
    unresolved: initial.unresolvedTotal,
  });
  await expect
    .poll(() => drawn(page))
    .toEqual({
      edges: initial.total,
      papers: initial.paperTotal,
      unresolved: initial.unresolvedTotal,
    });
  await expect(
    page.getByRole("button", { name: `全${initial.total}関係を地図に表示` }),
  ).toHaveCount(0);
  await page.getByRole("button", { name: "探索の骨格に戻す" }).click();
  await expect.poll(() => mapScope(page)).toEqual(initial);

  // The relation list holds every relation, paged; reaching it from the
  // enlarged map leaves the enlarged map first.
  const frame = page.locator(".citation-map-frame");
  await page.getByRole("button", { name: "拡大表示", exact: true }).click();
  await expect(frame).toHaveClass(/expanded/);
  await page.getByRole("button", { name: "関係一覧で全件を読む" }).click();
  await expect(frame).not.toHaveClass(/expanded/);
  await expect(page.locator("[inert]")).toHaveCount(0);
  const list = page.locator("details#citation-relations");
  await expect(list).toHaveAttribute("open", "");
  await expect(list.locator("summary")).toBeFocused();
  const articles = list.locator("article");
  await expect(articles).toHaveCount(Math.min(50, initial.total));
  if (initial.total > 50) {
    await list.getByRole("button", { name: /^さらに \d+ 件を表示/ }).click();
    await expect(articles).toHaveCount(Math.min(100, initial.total));
  }

  // Selecting a listed paper draws it with a path from the root and moves to it.
  // The last identified target on the first page; usually not drawn yet.
  const identified = articles.filter({
    hasNot: page.getByRole("button", { name: "未同定", exact: true }),
  });
  await identified.last().getByRole("button").nth(1).click();
  const detail = page.getByRole("complementary", { name: "引用論文の詳細" });
  await expect(detail).toBeVisible();
  const selected = new URL(page.url()).searchParams.get("citationPaper")!;
  expect(selected).toBeTruthy();
  const node = page.locator(`.react-flow__node[data-id='${selected}']`);
  await expect(node).toHaveClass(/selected/);
  await expect.poll(() => inCanvas(page, selected)).toBeTruthy();
  const tools = page.getByRole("toolbar", { name: "地図の操作" });
  const root = await page
    .locator(".react-flow__node.root")
    .getAttribute("data-id");
  await tools.getByRole("button", { name: "起点へ" }).click();
  await expect.poll(() => inCanvas(page, root!)).toBeTruthy();
  await tools.getByRole("button", { name: "選択論文へ" }).click();
  await expect.poll(() => inCanvas(page, selected)).toBeTruthy();
  await tools.getByRole("button", { name: "全体表示" }).click();
  await expect
    .poll(async () => {
      for (const id of await page
        .locator(".citation-canvas .react-flow__node")
        .evaluateAll((nodes) => nodes.map((n) => n.getAttribute("data-id")!)))
        if (!(await inCanvas(page, id))) return false;
      return true;
    })
    .toBeTruthy();
  // After closing, the selection's neighbourhood stays drawn.
  await detail.getByRole("button", { name: "閉じる (Esc)" }).click();
  await expect(detail).toHaveCount(0);
  await expect(node).toHaveCount(1);
  await noHorizontalScroll(page);
  expect(errors).toEqual([]);
});

test("issue counts stay beside the map for every role and each issue's evidence is reachable", async ({
  page,
}) => {
  await page.setViewportSize({ width: 1440, height: 900 });
  await page.goto(wasb);
  const health = page.getByRole("group", { name: "問題と照会の状態" });
  const heading = page.locator("#citation-issues h3");
  const issueCount = Number(
    (await heading.textContent())!.match(/問題箇所 \((\d+)\)/)![1],
  );
  const healthText = await health.textContent();
  expect(healthText).toContain(`問題箇所 ${issueCount}`);
  for (const role of ["comparison", "related", "benchmark", ""]) {
    await page.getByLabel("引用の役割", { exact: true }).selectOption(role);
    await expect(health).toHaveText(healthText!);
    await expect(heading).toHaveText(`問題箇所 (${issueCount})`);
  }
  // The chip jumps to the issue list.
  await health.getByRole("button", { name: /^問題箇所/ }).click();
  await expect(heading).toBeFocused();
  const issues = page.getByRole("region", { name: "探索の問題箇所" });
  const groups = issues.locator("details.citation-issue-group");
  // The premise: more issues than fit open, so groups start collapsed.
  expect(issueCount).toBeGreaterThan(10);
  await expect(
    issues.locator("details.citation-issue-group[open]"),
  ).toHaveCount(0);
  const sum = async () =>
    (await issues.locator(".citation-issue-count").allTextContents())
      .map(Number)
      .reduce((a, b) => a + b, 0);
  expect(await sum()).toBe(issueCount);
  await issues.getByRole("button", { name: "問題種別ごと" }).click();
  expect(await sum()).toBe(issueCount);
  const largest = groups.first();
  await largest.locator(":scope > summary").click();
  await expect(largest).toHaveAttribute("open", "");
  const size = Number(
    await largest.locator(".citation-issue-count").textContent(),
  );
  const items = largest.locator(".citation-issue");
  await expect(items).toHaveCount(Math.min(10, size));
  const first = items.first();
  await expect(
    first.locator(".citation-original, .citation-fetch-failure").first(),
  ).toBeVisible();
  if (await first.locator(".citation-evidence").count()) {
    await expect(first).toContainText("判断理由");
    await expect(first).toContainText("根拠の位置");
  }
  if (size > 10) {
    await largest.getByRole("button", { name: /^さらに \d+ 件を表示/ }).click();
    await expect(items).toHaveCount(Math.min(20, size));
  }
  // An issue leads to its citing paper's detail.
  await first.locator(".related-link").click();
  await expect(
    page.getByRole("complementary", { name: "引用論文の詳細" }),
  ).toBeVisible();
});

test("the knowledge graph fits, keeps its controls and does not scroll sideways at three sizes", async ({
  page,
}) => {
  for (const size of sizes) {
    await page.setViewportSize(size);
    await page.goto("/?view=graph");
    const graph = page.locator(".graph-container");
    // Hundreds of nodes; allow the first layout in a cold dev server.
    await expect(graph.locator(".react-flow__node").first()).toBeAttached({
      timeout: 20000,
    });
    await expect(page.locator(".graph-toggle")).toBeVisible();
    const controls = graph.locator(".react-flow__controls");
    await controls.scrollIntoViewIfNeeded();
    await expect(controls).toBeVisible();
    const box = (await graph.boundingBox())!;
    const c = (await controls.boundingBox())!;
    expect(c.y + c.height).toBeLessThanOrEqual(box.y + box.height);
    // The initial fit is not clamped by the minimum zoom.
    const scale = await graph
      .locator(".react-flow__viewport")
      .evaluate((el) => new DOMMatrix(getComputedStyle(el).transform).a);
    expect(scale).toBeGreaterThan(0.005);
    await expect(graph.locator(".react-flow__minimap")).toBeVisible({
      visible: size.width > 700,
    });
    await noHorizontalScroll(page);
  }
});
