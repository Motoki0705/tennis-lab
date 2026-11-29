import { test, expect, type Page } from "@playwright/test";
import matter from "gray-matter";
import { readFileSync, readdirSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { classifyTag, TASK_TAG_ALIASES } from "../../src/lib/tag-groups";

// Expectations come from the live node frontmatter, never from fixed counts.
const nodeRoot = fileURLToPath(new URL("../../../nodes/", import.meta.url));
const nodes = readdirSync(nodeRoot, { withFileTypes: true })
  .filter((entry) => entry.isDirectory())
  .flatMap((entry) =>
    readdirSync(join(nodeRoot, entry.name))
      .filter((name) => /^\d{6}-(run|group)-.+\.md$/.test(name))
      .map((name) => {
        const data = matter(
          readFileSync(join(nodeRoot, entry.name, name), "utf8"),
        ).data;
        return {
          id: String(data.id),
          task: String(data.task),
          tags: Array.isArray(data.tags) ? data.tags.map(String) : [],
          status: data.status ? String(data.status) : "",
          provider: data.provider ? String(data.provider) : "",
        };
      }),
  );
type Meta = (typeof nodes)[number];
const tasks = new Set(nodes.map((n) => n.task));
const linked = (tag: string) =>
  ["task", "issue"].includes(classifyTag(tag, tasks).kind);
const inTask = (task: string) => nodes.filter((n) => n.task === task);
function tagCounts(subset: Meta[]): [string, number][] {
  const counts = new Map<string, number>();
  for (const n of subset)
    for (const tag of new Set(n.tags))
      counts.set(tag, (counts.get(tag) ?? 0) + 1);
  return [...counts].sort(
    (a, b) => b[1] - a[1] || (a[0] < b[0] ? -1 : a[0] > b[0] ? 1 : 0),
  );
}
const topTags = (subset: Meta[]) =>
  tagCounts(subset)
    .filter(([tag]) => !linked(tag))
    .slice(0, 10)
    .map(([tag, count]) => `タグ ${tag}（${count}件）`);
const tasksBySize = [...tasks].sort(
  (a, b) => inTask(b).length - inTask(a).length,
);
const escape = (text: string) => text.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
const taskButton = (page: Page, task: string) =>
  page.locator(".sidebar").getByRole("button", {
    name: new RegExp(`^${escape(task.replaceAll("_", " "))}\\s*\\d+$`),
  });
const nodeCount = (page: Page, count: number) =>
  expect(
    page.locator(".timeline").getByText(`${count} 件のノード`, { exact: true }),
  ).toBeVisible();
const detailToggle = (page: Page) =>
  page.getByRole("button", { name: /^詳細条件/ });

test("tag candidates follow the task in count order and low-frequency tags stay reachable", async ({
  page,
}) => {
  test.setTimeout(120000);
  const [first, second] = tasksBySize;
  expect(topTags(inTask(first))).not.toEqual(topTags(inTask(second)));
  await page.goto(`/?view=timeline&task=${first}`);
  await detailToggle(page).click();
  await page.getByRole("button", { name: "件数順", exact: true }).click();
  const flatChips = page.locator(".tag-section--flat .tag-chip");
  await expect(flatChips).toHaveCount(topTags(inTask(first)).length);
  expect(
    await flatChips.evaluateAll((els) =>
      els.map((e) => e.getAttribute("aria-label")),
    ),
  ).toEqual(topTags(inTask(first)));

  await taskButton(page, second).click();
  await expect(flatChips.first()).toHaveAttribute(
    "aria-label",
    topTags(inTask(second))[0],
  );
  expect(
    await flatChips.evaluateAll((els) =>
      els.map((e) => e.getAttribute("aria-label")),
    ),
  ).toEqual(topTags(inTask(second)));

  // The last single-node tag of "その他" (unclassified, not a task or Issue).
  const others = tagCounts(inTask(second)).filter(
    ([tag]) => classifyTag(tag, tasks).kind === "other",
  );
  const rareIndex = others.findLastIndex(
    ([tag, count]) => count === 1 && /^[a-z][a-z0-9-]+$/.test(tag),
  );
  expect(rareIndex).toBeGreaterThanOrEqual(0);
  const [rareTag] = others[rareIndex];
  const rareChip = page.getByRole("button", {
    name: `タグ ${rareTag}（1件）`,
    exact: true,
  });
  await page.getByRole("button", { name: "種類別", exact: true }).click();
  const other = page.locator(".tag-section[data-kind='other']");
  if (rareIndex >= 10) {
    // Outside the initial top 10: reachable through "すべて表示".
    await expect(rareChip).toHaveCount(0);
    await other.getByRole("button", { name: /^すべて表示/ }).click();
    await expect(rareChip).toBeVisible();
    await other.getByRole("button", { name: /^上位10件に戻す/ }).click();
    await expect(rareChip).toHaveCount(0);
  }
  await page.getByRole("textbox", { name: "タグ名で絞り込む" }).fill(rareTag);
  await expect(rareChip).toBeVisible();
  await rareChip.click();
  await expect(rareChip).toHaveAttribute("aria-pressed", "true");
  await expect(page).toHaveURL(
    (url) => url.searchParams.get("tag") === rareTag,
  );
  await nodeCount(page, 1);
  const expectedId = inTask(second).find((n) => n.tags.includes(rareTag))!.id;
  await expect(page.locator(".timeline .row-id")).toHaveText([expectedId]);
});

test("a selected tag that drops to zero stays visible, removable, and clear-all resets", async ({
  page,
}) => {
  test.setTimeout(120000);
  // A tag present in one task and absent from another, both picked from data.
  const pair = tasksBySize
    .flatMap((a) =>
      tasksBySize
        .filter((b) => b !== a)
        .map((b) => {
          const absent = new Set(inTask(b).flatMap((n) => n.tags));
          const tag = tagCounts(inTask(a)).find(
            ([t]) => !linked(t) && !absent.has(t),
          );
          return tag ? { a, b, tag: tag[0], count: tag[1] } : null;
        }),
    )
    .find((x) => x !== null)!;
  expect(pair).toBeTruthy();
  await page.goto(
    `/?view=timeline&task=${pair.a}&tag=${encodeURIComponent(pair.tag)}`,
  );
  await nodeCount(page, pair.count);
  const tagChip = page.getByRole("button", {
    name: new RegExp(`^タグ「${escape(pair.tag)}」の条件を解除`),
  });
  await expect(tagChip).toBeVisible();

  await taskButton(page, pair.b).click();
  await expect(tagChip).toHaveAttribute("data-state", "warn");
  await expect(tagChip).toContainText("0件");
  await expect(page.getByText("該当する実験がありません")).toBeVisible();
  await expect(
    page.getByRole("button", {
      name: new RegExp(`^タグ「${escape(pair.tag)}」を外す`),
    }),
  ).toBeVisible();
  await expect(page).toHaveURL(
    (url) => url.searchParams.get("tag") === pair.tag,
  );

  // Keyboard removal keeps focus inside the applied-conditions bar.
  await tagChip.focus();
  await page.keyboard.press("Enter");
  await expect(page).toHaveURL((url) => !url.searchParams.has("tag"));
  await nodeCount(page, inTask(pair.b).length);
  await expect(
    page.getByRole("button", { name: /^タスク「.+」の条件を解除/ }),
  ).toBeFocused();

  await page
    .getByRole("textbox", { name: "検索", exact: true })
    .fill("no-such-experiment");
  await expect(page.getByText("該当する実験がありません")).toBeVisible();
  await page
    .getByRole("button", { name: "条件をすべて解除", exact: true })
    .click();
  await expect(page).toHaveURL(
    (url) => !url.searchParams.has("task") && !url.searchParams.has("query"),
  );
  await nodeCount(page, nodes.length);
  await expect(page.getByText("なし（すべてを表示）")).toBeVisible();
});

test("a listed hyphenated task tag offers the task condition and stays an exact raw tag", async ({
  page,
}) => {
  test.setTimeout(120000);
  const alias = TASK_TAG_ALIASES.find(
    ([tag, task]) =>
      tasks.has(task) &&
      nodes.some((n) => n.task === task && n.tags.includes(tag)),
  );
  expect(alias).toBeDefined();
  const [tag, task] = alias!;
  const tagged = nodes.filter((n) => n.tags.includes(tag)).length;
  await page.goto("/?view=timeline");
  await detailToggle(page).click();
  await page.getByRole("textbox", { name: "タグ名で絞り込む" }).fill(tag);
  const section = page.locator(".tag-section--linked");
  // Scope to the alias row: the search also matches an exact task-name tag.
  const item = section.locator("li.tag-linked").filter({
    has: page.getByRole("button", {
      name: new RegExp(`^タグ ${escape(tag)}（\\d+件）$`),
    }),
  });
  const chip = item.getByRole("button", {
    name: `タグ ${tag}（${tagged}件）`,
    exact: true,
  });
  const label = `タスク ${task.replaceAll("_", " ")}`;
  const route = item.getByRole("button", {
    name: `${label}で絞る（${inTask(task).length}件）`,
    exact: true,
  });
  await expect(item).toHaveCount(1);
  await expect(chip).toBeVisible();
  await expect(route).toBeVisible();

  // Selecting the raw tag still matches the tag exactly.
  await chip.click();
  await expect(page).toHaveURL((url) => url.searchParams.get("tag") === tag);
  await nodeCount(page, tagged);

  // The route replaces that tag with the task condition.
  await route.click();
  await expect(page).toHaveURL(
    (url) =>
      url.searchParams.get("task") === task && !url.searchParams.has("tag"),
  );
  await nodeCount(page, inTask(task).length);
  await expect(item.getByText(`${label}: 適用中`)).toBeVisible();
});

test("?tag= stays an exact match after reload and in the knowledge graph", async ({
  page,
}) => {
  test.setTimeout(120000);
  // A tag whose name is contained in another tag, so substring matching would differ.
  const all = tagCounts(nodes);
  const exact = all.find(
    ([tag]) =>
      !linked(tag) &&
      nodes.some(
        (n) => !n.tags.includes(tag) && n.tags.some((t) => t.includes(tag)),
      ),
  );
  expect(exact).toBeDefined();
  const [tag, count] = exact!;
  await page.goto(`/?view=timeline&tag=${encodeURIComponent(tag)}`);
  await nodeCount(page, count);
  await page.reload();
  await nodeCount(page, count);
  const result = page.locator(".active-filters__result");
  await expect(result).toHaveText(`${count} / ${nodes.length} 件`);
  await page.getByRole("button", { name: "知識グラフ", exact: true }).click();
  await expect(page.locator(".react-flow")).toBeVisible();
  await expect(result).toHaveText(`${count} / ${nodes.length} 件`);
  await expect(page).toHaveURL(
    (url) =>
      url.searchParams.get("tag") === tag &&
      url.searchParams.get("view") === "graph",
  );
  await page.reload();
  await expect(result).toHaveText(`${count} / ${nodes.length} 件`);
});

test("a shared URL naming Object.prototype members renders removable conditions", async ({
  page,
}) => {
  test.setTimeout(120000);
  const errors: string[] = [];
  page.on("pageerror", (error) => errors.push(String(error)));
  const url = {
    status: "__proto__",
    provider: "constructor",
    tag: "constructor",
    issue: "toString",
    paperFilter: "hasOwnProperty",
  };
  // The status, provider and tag alone already leave nothing to show.
  expect(
    nodes.filter(
      (n) =>
        n.status === url.status &&
        n.provider === url.provider &&
        n.tags.includes(url.tag),
    ),
  ).toHaveLength(0);
  const tagWarning = nodes.some((n) => n.tags.includes(url.tag))
    ? "0件"
    : "未登録";
  const chip = (label: string, value: string) =>
    page.getByRole("button", {
      name: new RegExp(`^${label}「${escape(value)}」の条件を解除`),
    });
  const chips = [
    chip("状態", url.status),
    chip("記録者", url.provider),
    chip("タグ", url.tag),
    chip("Issue", `#${url.issue}`),
    chip("関連論文", url.paperFilter),
  ];
  const result = page.locator(".active-filters__result");

  for (const view of ["graph", "timeline"]) {
    await page.goto(`/?view=${view}&${new URLSearchParams(url)}`);
    await expect(result).toHaveText(`0 / ${nodes.length} 件`);
    for (const c of chips) await expect(c).toBeVisible();
    await expect(chips[2]).toContainText(tagWarning);
    await expect(
      page.getByText(
        view === "graph"
          ? "該当するノードがありません。"
          : "該当する実験がありません",
      ),
    ).toBeVisible();
    // The detail panel lists the unknown values as 0-count choices.
    const toggle = detailToggle(page);
    await toggle.click();
    const panel = page.getByRole("region", { name: "詳細条件" });
    await expect(panel.getByRole("combobox", { name: /^記録者/ })).toHaveValue(
      url.provider,
    );
    await expect(panel.getByRole("combobox", { name: /^Issue/ })).toHaveValue(
      url.issue,
    );
    await expect(panel.getByText(`選択中のタグ「${url.tag}」`)).toBeVisible();
    await toggle.click();
    await expect(panel).toHaveCount(0);
  }

  // Each condition is removable by keyboard; clearing the rest restores everything.
  await chips[0].focus();
  await page.keyboard.press("Enter");
  await expect(page).toHaveURL((u) => !u.searchParams.has("status"));
  await expect(chips[0]).toHaveCount(0);
  await expect(chips[1]).toBeFocused();
  await page
    .getByRole("button", { name: "条件をすべて解除", exact: true })
    .click();
  await nodeCount(page, nodes.length);
  for (const c of chips) await expect(c).toHaveCount(0);
  expect(errors).toEqual([]);
});

for (const [width, height] of [
  [1440, 900],
  [1280, 720],
  [390, 844],
] as const) {
  test(`keyboard selection, expansion and removal at ${width}x${height}`, async ({
    page,
  }) => {
    test.setTimeout(120000);
    await page.setViewportSize({ width, height });
    const task = tasksBySize[0];
    const [topTag] = tagCounts(inTask(task)).find(([t]) => !linked(t))!;
    await page.goto(`/?view=timeline&task=${task}`);
    const toggle = detailToggle(page);
    await toggle.focus();
    await page.keyboard.press("Enter");
    await expect(toggle).toHaveAttribute("aria-expanded", "true");
    const panel = page.getByRole("region", { name: "詳細条件" });
    await expect(panel).toBeVisible();
    expect(
      await page.evaluate(
        () => document.documentElement.scrollWidth <= innerWidth,
      ),
    ).toBeTruthy();
    for (const control of [
      toggle,
      page.getByRole("button", { name: "条件をすべて解除", exact: true }),
      page.getByRole("textbox", { name: "タグ名で絞り込む" }),
    ]) {
      await control.scrollIntoViewIfNeeded();
      await expect(control).toBeInViewport();
    }

    // Expand a section with the keyboard when it has hidden candidates.
    const more = panel.getByRole("button", { name: /^すべて表示/ }).first();
    if (await more.count()) {
      await more.focus();
      await page.keyboard.press("Enter");
      await expect(
        panel.getByRole("button", { name: /^上位10件に戻す/ }).first(),
      ).toBeVisible();
    }

    // Search, move to the first candidate with ↓ and select it with Enter.
    const search = page.getByRole("textbox", { name: "タグ名で絞り込む" });
    await search.fill(topTag);
    await search.press("ArrowDown");
    const chip = panel.locator(".tag-chip").first();
    await expect(chip).toBeFocused();
    const label = await chip.getAttribute("aria-label");
    await page.keyboard.press("Enter");
    const selected = label!.replace(/^タグ (.+)（\d+件）$/, "$1");
    await expect(page).toHaveURL(
      (url) => url.searchParams.get("tag") === selected,
    );
    await expect(chip).toHaveAttribute("aria-pressed", "true");

    // Escape clears the name search first, then closes and returns focus.
    await search.focus();
    await page.keyboard.press("Escape");
    await expect(search).toHaveValue("");
    await page.keyboard.press("Escape");
    await expect(panel).toHaveCount(0);
    await expect(toggle).toBeFocused();
    await expect(toggle).toHaveAttribute("aria-expanded", "false");

    // The applied tag is visible outside the closed panel and removable by keyboard.
    const tagChip = page.getByRole("button", {
      name: new RegExp(`^タグ「${escape(selected)}」の条件を解除`),
    });
    await expect(tagChip).toBeVisible();
    await tagChip.focus();
    await page.keyboard.press("Enter");
    await expect(page).toHaveURL((url) => !url.searchParams.has("tag"));
    expect(
      await page.evaluate(
        () => document.documentElement.scrollWidth <= innerWidth,
      ),
    ).toBeTruthy();
  });
}
