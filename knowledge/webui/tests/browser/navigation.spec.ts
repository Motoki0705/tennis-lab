import { expect, test, type Page } from "@playwright/test";

const ACCAD_TRAIN = "run-plcs-accad-gvhmr-meiji-1000-v1-train";
const ACCAD_DATA = "run-plcs-accad-gvhmr-meiji-1000-v1";

const detail = (page: Page) => page.getByRole("complementary", { name: "実験の詳細" });
const tabs = (page: Page) => page.getByRole("navigation", { name: "表示切替" });

test.describe("without JavaScript", () => {
  test.use({ javaScriptEnabled: false });

  test("the server renders the view and the detail named in the URL", async ({ page }) => {
    await page.goto("/?view=summary");
    await expect(page.locator(".summary-document")).toContainText("Tennis Lab Knowledge Summary");
    await expect(tabs(page).getByRole("button", { name: "研究サマリー", exact: true })).toHaveAttribute(
      "aria-current",
      "page",
    );
    await expect(page.getByRole("navigation", { name: "目次" }).getByRole("link").first()).toBeVisible();

    await page.goto(`/?node=${ACCAD_TRAIN}`);
    await expect(detail(page).getByRole("heading", { level: 2 })).toHaveText(
      "ACCAD・GVHMR混合1000シーンのPLCS学習とテスト可視化",
    );
  });
});

test("the theme follows the system until chosen, and the choice is remembered", async ({ page }) => {
  const html = page.locator("html");
  await page.emulateMedia({ colorScheme: "light" });
  await page.goto("/");
  await expect(html).toHaveAttribute("data-theme", "light");
  await page.getByRole("button", { name: "ダークテーマに切り替える" }).click();
  await expect(html).toHaveAttribute("data-theme", "dark");
  // The stored choice wins over the system preference on the next visit.
  await page.reload();
  await expect(html).toHaveAttribute("data-theme", "dark");
  await expect(page.getByRole("button", { name: "ライトテーマに切り替える" })).toBeVisible();
  await page.getByRole("button", { name: "ライトテーマに切り替える" }).click();
  await page.emulateMedia({ colorScheme: "dark" });
  await page.reload();
  await expect(html).toHaveAttribute("data-theme", "light");
});

test("views and opened records are history entries; typing filters is not", async ({ page }) => {
  await page.goto("/?task=plcs");
  await tabs(page).getByRole("button", { name: "知識グラフ", exact: true }).click();
  await expect(page.locator(".react-flow")).toBeVisible();
  await page.getByRole("textbox", { name: "検索", exact: true }).pressSequentially("accad");
  await expect(page).toHaveURL((url) => url.searchParams.get("query") === "accad");
  await tabs(page).getByRole("button", { name: "研究サマリー", exact: true }).click();
  await expect(page.locator(".summary-document")).toBeVisible();

  // Back returns to the graph with the whole search, not to each keystroke.
  await page.goBack();
  await expect(page).toHaveURL(
    (url) => url.searchParams.get("view") === "graph" && url.searchParams.get("query") === "accad",
  );
  await expect(page.locator(".react-flow")).toBeVisible();
  await page.goBack();
  await expect(page).toHaveURL((url) => url.searchParams.get("view") === "timeline" && !url.searchParams.has("query"));
  await expect(page.locator(".timeline")).toBeVisible();

  // Opening a record is a step back can undo; the next page of the list is another.
  await page.locator(".experiment-row .experiment-main").first().click();
  await expect(detail(page)).toBeVisible();
  await page.goBack();
  await expect(detail(page)).toHaveCount(0);
  await page.goForward();
  await expect(detail(page)).toBeVisible();
  await page.keyboard.press("Escape");
  await expect(detail(page)).toHaveCount(0);
  await page.locator(".pagination").getByRole("button", { name: "次へ" }).click();
  await expect(page).toHaveURL((url) => url.searchParams.get("page") === "2");
  await page.goBack();
  await expect(page).toHaveURL((url) => !url.searchParams.has("page"));
  await expect(page.locator(".pagination")).toContainText(/1 \/ \d+/);
});

test("keyboard shortcuts switch views and step through records, but never while typing", async ({ page }) => {
  await page.goto("/?task=plcs");
  await page.keyboard.press("2");
  await expect(page).toHaveURL((url) => url.searchParams.get("view") === "graph");
  await page.keyboard.press("1");
  await expect(page).toHaveURL((url) => url.searchParams.get("view") === "timeline");

  const search = page.getByRole("textbox", { name: "検索", exact: true });
  await page.keyboard.press("/");
  await expect(search).toBeFocused();
  await page.keyboard.type("j2");
  await expect(search).toHaveValue("j2");
  await expect(page).toHaveURL((url) => url.searchParams.get("view") === "timeline");
  await expect(detail(page)).toHaveCount(0);
  await search.fill("");
  await search.blur();

  const titles = page.locator(".experiment-row h3");
  const [first, second] = [await titles.nth(0).innerText(), await titles.nth(1).innerText()];
  const heading = detail(page).getByRole("heading", { level: 2 });
  await page.keyboard.press("j");
  await expect(heading).toHaveText(first);
  await expect(detail(page).locator(".panel-position")).toHaveText(/^1 \/ \d+$/);
  await page.keyboard.press("j");
  await expect(heading).toHaveText(second);
  await expect(detail(page).locator(".panel-position")).toHaveText(/^2 \/ \d+$/);
  await detail(page).getByRole("button", { name: "前の記録 (k)" }).click();
  await expect(heading).toHaveText(first);
  await expect(detail(page).getByRole("button", { name: "前の記録 (k)" })).toBeDisabled();

  await page.keyboard.press("?");
  const help = page.getByRole("dialog", { name: "キーボードショートカット" });
  await expect(help).toBeVisible();
  // Shortcuts other than "?" wait while the help is open.
  await page.keyboard.press("2");
  await expect(page).toHaveURL((url) => url.searchParams.get("view") === "timeline");
  await page.keyboard.press("Escape");
  await expect(help).toHaveCount(0);
  await expect(detail(page)).toBeVisible();
});

test("a closed detail returns focus to the row that opened it", async ({ page }) => {
  await page.goto("/?task=plcs");
  const row = page.locator(".experiment-row .experiment-main").nth(1);
  await row.click();
  await expect(detail(page).getByRole("heading", { level: 2 })).toBeFocused();
  await detail(page).getByRole("button", { name: "閉じる (Esc)" }).click();
  await expect(detail(page)).toHaveCount(0);
  await expect(row).toBeFocused();
});

test("node detail loads its body on demand and lays out the record", async ({ page, request }) => {
  const response = await request.get(`/api/nodes/${ACCAD_TRAIN}`);
  expect(response.status()).toBe(200);
  const json = await response.json();
  expect(json.ok).toBe(true);
  expect(json.detail.bodyHtml).toContain("位置誤差0.382341");
  expect(json.detail.repro.commit).toBe("59e02af5c548a94fc36d9b64971f94a958410ce7");
  expect((await request.get("/api/nodes/run-does-not-exist")).status()).toBe(404);
  expect((await request.get("/api/nodes/Not_A_Node")).status()).toBe(400);

  // The rendered body is not part of the page; opening the record fetches it.
  const fetched = page.waitForRequest((r) => new URL(r.url()).pathname === `/api/nodes/${ACCAD_TRAIN}`);
  await page.goto(`/?node=${ACCAD_TRAIN}`);
  await fetched;
  const panel = detail(page);
  await expect(panel.locator(".metric-tile")).toHaveCount(6);
  await expect(panel.getByRole("region", { name: "本文" })).toContainText("位置誤差0.382341");
  const related = panel.getByRole("region", { name: "関連する記録" });
  await expect(related.getByRole("heading", { name: /前提/ })).toBeVisible();
  await related.getByRole("button", { name: /GVHMR\/ACCAD混合1000シーンの生成と分割検証/ }).click();
  await expect(page).toHaveURL((url) => url.searchParams.get("node") === ACCAD_DATA);
  await expect(panel.getByRole("region", { name: "関連する記録" }).getByRole("heading", { name: /後続/ })).toBeVisible();
  await page.goBack();
  await expect(page).toHaveURL((url) => url.searchParams.get("node") === ACCAD_TRAIN);
  const repro = panel.getByRole("region", { name: "再現" });
  await expect(repro.getByRole("link", { name: /59e02af5c548/ })).toHaveAttribute(
    "href",
    "https://github.com/Motoki0705/tennis-lab/commit/59e02af5c548a94fc36d9b64971f94a958410ce7",
  );
  await expect(repro.getByRole("button", { name: /コマンドをコピー/ })).toBeVisible();
});

test("the summary contents mark the section being read and jump to a section", async ({ page }) => {
  await page.goto("/?view=summary");
  const toc = page.getByRole("navigation", { name: "目次" });
  const links = toc.getByRole("link");
  await expect(links.first()).toHaveAttribute("aria-current", "location");
  const target = links.nth(3);
  const id = (await target.getAttribute("href"))!.slice(1);
  await target.click();
  await expect(page.locator(`[id="${id}"]`)).toBeInViewport();
  await expect(page.locator(`[id="${id}"]`)).toBeFocused();
  await expect(target).toHaveAttribute("aria-current", "location");
  await expect(toc.locator("[aria-current]")).toHaveCount(1);
});

test("comparison marks conflicting and partly recorded keys and can show only differences", async ({ page }) => {
  const compare = async (ids: string[]) => {
    for (const id of ids) await page.getByLabel(`${id} を比較`, { exact: true }).check();
    await page.getByRole("button", { name: `実験比較 (${ids.length})` }).click();
  };
  const group = (title: string) =>
    page.locator(".comparison-table tbody", { has: page.locator("th[scope=rowgroup]", { hasText: title }) });

  // The data run records frames, the training run does not: a partial key, not a conflict.
  await page.goto("/?task=plcs&query=accad");
  await compare([ACCAD_DATA, ACCAD_TRAIN]);
  const frames = group("指標").locator('tr[data-key="frames"]');
  await expect(frames).toHaveAttribute("data-differs", "true");
  await expect(frames).not.toHaveAttribute("data-conflict");
  await expect(frames.locator("th")).toContainText("一部のみ記録");

  // Two epochs of one pilot share their setup and differ in their results.
  await page.goto("/?task=event_vlm&query=mixed-sft-epoch");
  await compare(["run-i4370-mixed-sft-epoch-02-readiness-pilot", "run-i4370-mixed-sft-epoch-03-readiness-pilot"]);
  const seed = group("設定").locator('tr[data-key="seed"]');
  const pass = group("指標").locator('tr[data-key="pass_at_1"]');
  await expect(seed).not.toHaveAttribute("data-differs");
  await expect(pass).toHaveAttribute("data-conflict", "true");
  await expect(pass.locator("th")).toContainText("値が異なる");
  const toggle = page.getByRole("checkbox", { name: /差分のある項目だけ表示/ });
  const differing = Number((await toggle.locator("xpath=..").innerText()).match(/（(\d+)）/)![1]);
  await toggle.check();
  await expect(seed).toHaveCount(0);
  await expect(pass).toBeVisible();
  const rows = page.locator(".comparison-table tbody tr[data-key]");
  await expect(rows).toHaveCount(differing);
  await expect(page.locator(".comparison-table tbody tr[data-key]:not([data-differs])")).toHaveCount(0);
});

test("a retired task is listed apart and leads to its successor", async ({ page }) => {
  await page.goto("/");
  const retired = page.locator(".sidebar .task-list--retired");
  const task = retired.getByRole("button", { name: /^ball refiner\s*\d+$/ });
  await expect(task).toHaveAccessibleDescription("廃止したタスク（2026-10-06から）。後継は ball refiner 3d");
  await task.click();
  await expect(page.locator(".badge--retired")).toHaveText("廃止（2026-10-06〜）");
  await page.locator(".task-successor").getByRole("button", { name: "ball refiner 3d" }).click();
  await expect(page).toHaveURL((url) => url.searchParams.get("task") === "ball_refiner_3d");
  await expect(page.locator(".badge--retired")).toHaveCount(0);
});
