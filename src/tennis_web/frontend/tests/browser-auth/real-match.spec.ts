import { expect, test } from "@playwright/test";

import type { components } from "../../src/lib/contract/openapi.generated";
import copy from "../../src/lib/contract/statistics-ja.json";
import { estimateRuleLabel, estimateTableLabel, isConflictReason, metricPresentation } from "../../src/lib/contract/statistics-copy";
import { PROXY_CONTROL, PROXY_ORIGIN } from "./app-servers";
import { admin, apiOrigin, authorization, matchId, matchUrl, requestAccess } from "./fixture";

test("an approved player can retry the same match after the API goes offline", async ({ page }, info) => {
  test.setTimeout(60_000);
  await requestAccess(page);
  await page.goto(matchUrl);
  const summary = page.getByRole("heading", { name: "試合の流れ" });
  await expect(summary).toBeVisible();

  expect((await page.request.post(`${PROXY_CONTROL}/stop`)).status()).toBe(204);
  try {
    await expect(page.request.get(`${PROXY_ORIGIN}/healthz`)).rejects.toThrow("ECONNREFUSED");
    await page.reload();
    await expect(page.getByRole("heading", { name: "試合データに接続できません" })).toBeVisible();
    await expect(summary).toBeHidden();
    await expect(page).toHaveURL(new RegExp(`${matchUrl}$`));
    await page.screenshot({ path: info.outputPath("offline.png") });
  } finally {
    expect((await page.request.post(`${PROXY_CONTROL}/start`)).status()).toBe(204);
  }
  await page.getByRole("button", { name: "再試行", exact: true }).click();
  await expect(summary).toBeVisible();
  await expect(page).toHaveURL(new RegExp(`${matchUrl}$`));
});

test("a stale generation is explained and the match can be retried", async ({ page }) => {
  test.setTimeout(60_000);
  await requestAccess(page);
  const setStale = (enabled: boolean) => page.request.post(`${apiOrigin}/browser-fixture/metrics-stale`, {
    params: { match_id: matchId, enabled },
  });
  expect((await setStale(true)).status()).toBe(200);
  try {
    await page.goto(matchUrl);
    await expect(page.getByRole("heading", { name: "試合の集計を更新する必要があります" })).toBeVisible();
    await expect(page.getByRole("heading", { name: "試合の流れ" })).toBeHidden();
  } finally {
    expect((await setStale(false)).status()).toBe(200);
  }
  await page.getByRole("button", { name: "再試行", exact: true }).click();
  await expect(page.getByRole("heading", { name: "試合の流れ" })).toBeVisible();
});

type Detail = components["schemas"]["MatchDetail"];

function checkSavedEvidence(match: Detail) {
  const metrics = new Set(match.metricDefinitions.map(({ id }) => id.replace(/:match$/, "")));
  const reasons = new Set<string>();
  const rules = new Set<string>();
  const tables = new Set<string>();
  const best = match.source.estimationMode === "best_estimate";
  const mismatches: string[] = [];
  for (const { value, evidence } of match.metrics) {
    if (!evidence) throw new Error("Expected saved metric evidence.");
    const groups = evidence.estimatedInputBreakdown;
    if (best ? !Array.isArray(groups) : groups !== undefined) mismatches.push(evidence.snapshotId);
    if ((groups ?? []).reduce((n, g) => n + g.count, 0) !== evidence.estimatedInputCount) mismatches.push(evidence.snapshotId);
    for (const { rule, reason, table } of groups ?? []) {
      rules.add(rule);
      reasons.add(reason);
      tables.add(table);
    }
    for (const code of Object.keys(evidence.unknownByReason ?? {})) reasons.add(code);
    for (const code of Object.keys(evidence.excludedByReason ?? {})) reasons.add(code);
    for (const item of [value, evidence.strictValue]) {
      if (item?.kind !== "unavailable") continue;
      for (const code of item.reason.split(",")) reasons.add(code.trim());
    }
  }
  expect([...metrics].filter((metric) => !Object.hasOwn(copy.metrics, metric))).toEqual([]);
  expect([...reasons].filter((reason) => !Object.hasOwn(copy.reasons, reason))).toEqual([]);

  expect(mismatches).toEqual([]);
  expect([...rules].filter((rule) => !Object.hasOwn(copy.estimateRules, rule))).toEqual([]);
  expect([...tables].filter((table) => !Object.hasOwn(copy.estimateTables, table))).toEqual([]);
  if (best) expect(rules.size).toBeGreaterThan(0);
  for (const ending of match.pointEndings.causes) {
    for (const side of ["A", "B"] as const) {
      const cell = match.metrics.find((m) => m.metricId === "point.terminal_cause_count" && m.side === side
        && m.evidence?.filters.terminal_cause === ending.cause);
      expect(ending.estimatedInputCount[side]).toBe(cell?.evidence?.estimatedInputCount);
      expect(ending.estimatedInputBreakdown?.[side]).toEqual(cell?.evidence?.estimatedInputBreakdown);
    }
  }
  console.log(`${match.source.estimationMode} verified ${match.metrics.length} cells, ${rules.size} rules, ${tables.size} source tables`);
}

test("the match comparison uses Japanese copy and accounts for every saved metric and reason", async ({ page }) => {
  test.setTimeout(90_000);
  const { id, sid } = await requestAccess(page);
  const headers = authorization({ aud: "tennis-web-api", sub: id, sid });
  const route = `${apiOrigin}/v0/matches/m-${matchId}`;
  const response = await page.request.get(route, { headers });
  expect(response.status()).toBe(200);
  const match: Detail = await response.json();
  checkSavedEvidence(match);

  await page.goto(matchUrl);
  const board = page.getByRole("region", { name: "数字で比べる" });
  const summaries = board.locator("summary");
  const sideMetrics = new Set(match.metrics.filter(({ side, condition }) => side !== null && condition === null).map(({ metricId }) => metricId));
  await expect(summaries).toHaveCount(sideMetrics.size);
  for (const metricId of sideMetrics) {
    await expect(summaries.getByText(metricPresentation(metricId).label, { exact: true })).toHaveCount(1);
  }
  await expect(board).not.toContainText("Regular return games won.");
  await expect(board).not.toContainText("Confirmed aces.");
  await expect(board).toContainText("サービスエース数");
  await expect(board).toContainText("サービスエース率");
  const forced = summaries.filter({ hasText: /^フォーストエラー数/ });
  await forced.click();
  const detail = forced.locator("..");
  await expect(detail.getByText("相手に追い込まれたミスか判定できなかった").first()).toBeVisible();
  await expect(detail).not.toContainText(/error_assessment_undetermined|point_won/);

  // The reviewed fixture has one held point repeated across the cause cells.
  // The overview deliberately omits those conditioned team cells.
  const losses = page.getByRole("region", { name: "どうやって失点したか" });
  async function checkLossConflict(reading: Detail) {
    const held = reading.points.filter((p) => p.terminalCauseHoldReason === "human_review_conflict");
    expect(held).toHaveLength(1);
    expect(held[0].winner?.status).toBe("confirmed");
    const disclosure = losses.locator("details");
    if (await disclosure.getAttribute("open") === null) await disclosure.locator("summary").click();
    await expect(losses.getByText("矛盾による保留 1ポイント", { exact: true })).toBeVisible();
    await expect(losses.getByText("人が確認した結果と他の記録が食い違っていた 1ポイント", { exact: true })).toBeVisible();
    await expect(losses.getByText(`その他の保留 ${reading.pointEndings.excludedPoints - 1}ポイント`, { exact: true })).toBeVisible();
  }
  await checkLossConflict(match);

  if (match.bestEstimateAvailable) {
    await expect(detail).not.toContainText("得点したポイントは対象外");
    const rows = match.metrics.filter((m) => m.side && m.condition === null);
    const filled = rows.find((m) => m.evidence?.estimatedInputCount);
    expect(filled).toBeDefined();
    const summary = summaries.filter({ has: page.getByText(metricPresentation(filled!.metricId).label, { exact: true }) });
    await summary.click();
    const inputs = summary.locator("..");
    const group = filled!.evidence!.estimatedInputBreakdown![0];
    await expect(inputs.getByText("推定の根拠", { exact: true }).first()).toBeVisible();
    await expect(inputs.getByText(estimateRuleLabel(group.rule)).first()).toBeVisible();
    await expect(inputs.getByText(estimateTableLabel(group.table)).first()).toBeVisible();
    const conflict = rows.find(({ evidence }) => Object.keys({
      ...evidence?.unknownByReason, ...evidence?.excludedByReason,
    }).some(isConflictReason));
    if (conflict) {
      const row = summaries.filter({ has: page.getByText(metricPresentation(conflict.metricId).label, { exact: true }) });
      if (await row.locator("..").getAttribute("open") === null) await row.click();
      await expect(row.locator("..").getByText("矛盾", { exact: true }).first()).toBeVisible();
    }

    const strict = await page.request.get(route, { headers, params: { estimationMode: "strict" } });
    expect(strict.status()).toBe(200);
    const unfilled: Detail = await strict.json();
    expect(unfilled.source.estimationMode).toBe("strict");
    checkSavedEvidence(unfilled);
    const selector = page.getByRole("radio", { name: "strict", exact: true });
    await selector.click();
    await expect(selector).toBeChecked();
    await checkLossConflict(unfilled);
    await expect(board.getByText("推定の根拠", { exact: true })).toHaveCount(0);
    if (await detail.getAttribute("open") === null) await forced.click();
  }
  await expect(detail.getByText("得点したポイントは対象外").first()).toBeVisible();
});

test("an approved player sees the match's serve metrics and rows from the API", async ({ page }) => {
  test.setTimeout(60_000);
  const { id, sid } = await requestAccess(page);
  const headers = authorization({ aud: "tennis-web-api", sub: id, sid });
  const serveUrl = `${apiOrigin}/v0/matches/m-${matchId}/serves`;
  const response = await page.request.get(serveUrl, { headers });
  expect(response.status()).toBe(200);
  const analysis: components["schemas"]["ServeAnalysis"] = await response.json();
  const pairA = analysis.serves.filter(({ practicalPopulation, serverTeam }) =>
    (practicalPopulation === undefined ? serverTeam : practicalPopulation?.serverTeam) === "A").length;
  expect(pairA).toBeGreaterThan(0);

  await page.goto(`${matchUrl}/serve`);
  await expect(page.getByRole("heading", { name: "サーブ分析" })).toBeVisible();
  const stats = page.getByRole("region", { name: "サイドと得失点で比べる" });
  await expect(stats.getByRole("article")).toHaveCount(4);
  await expect(page.getByText(`サーブ一覧（${pairA}本）`, { exact: true })).toBeVisible();
});

test("the header follows the detail when the summary endpoint has a different generation", async ({ page }) => {
  test.setTimeout(60_000);
  const { id, sid } = await requestAccess(page);
  const headers = authorization({ aud: "tennis-web-api", sub: id, sid });
  const matchPath = `/v0/matches/m-${matchId}`;
  const summaryPath = `${apiOrigin}${matchPath}/summary`;
  const current = await page.request.get(summaryPath, { headers });
  expect(current.status()).toBe(200);
  const summary: components["schemas"]["MatchSummary"] = await current.json();
  const earlier = {
    ...summary,
    title: "旧世代の試合ヘッダー",
    source: { ...summary.source, generation: "earlier-generation" },
    result: { games: { A: 98765, B: 0 }, winner: "A", status: "confirmed" },
  };
  const setSummary = (data?: typeof earlier) => page.request.post(`${apiOrigin}/browser-fixture/match-summary`, {
    params: { match_id: matchId }, data,
  });
  expect((await setSummary(earlier)).status()).toBe(200);
  try {
    const [oldResponse, newResponse] = await Promise.all([
      page.request.get(summaryPath, { headers }),
      page.request.get(`${apiOrigin}${matchPath}?view=overview`, { headers }),
    ]);
    expect(oldResponse.status()).toBe(200);
    expect(newResponse.status()).toBe(200);
    expect((await oldResponse.json()).source.generation).toBe(earlier.source.generation);
    expect((await newResponse.json()).source.generation).toBe(summary.source.generation);

    await page.goto(matchUrl);
    await expect(page.getByRole("heading", { name: "試合の流れ" })).toBeVisible();
    const main = page.getByRole("main");
    const title = main.getByText(summary.title, { exact: true }).filter({ visible: true });
    await expect(title).toBeVisible();
    await expect(main.getByText(earlier.title).filter({ visible: true })).toHaveCount(0);

    await page.getByRole("navigation", { name: "試合の表示切り替え" })
      .getByRole("link", { name: "コート分析" }).click();
    await expect(page.getByRole("heading", { name: "コートで見る配球" })).toBeVisible();
    await expect(title).toBeVisible();
    await expect(main.getByText("98765", { exact: true }).filter({ visible: true })).toHaveCount(0);
  } finally {
    expect((await setSummary()).status()).toBe(200);
  }
});

test("positioning loads all position pages after switching from the summary", async ({ page }) => {
  test.setTimeout(60_000);
  await requestAccess(page);
  await page.goto(matchUrl);
  await expect(page.getByRole("heading", { name: "試合の流れ" })).toBeVisible();

  const path = `/v0/matches/m-${matchId}/positions`;
  const countReads = async () => {
    const response = await page.request.get(`${apiOrigin}/browser-fixture/match-requests`, { params: { path } });
    return await response.json() as number;
  };
  const before = await countReads();
  const tabs = page.getByRole("navigation", { name: "試合の表示切り替え" });
  await tabs.getByRole("link", { name: "ポジショニング" }).click();
  await expect(page.getByRole("heading", { name: "エリア別の位置割合" })).toBeVisible();
  expect(await countReads() - before).toBeGreaterThan(1);
  const selector = page.getByRole("radio", { name: "strict", exact: true });
  if (await selector.count()) {
    const zones = page.getByRole("region", { name: "エリア別の位置割合" });
    await page.getByRole("radio", { name: "ポイント終了" }).click();
    await zones.getByText("集計の内訳", { exact: true }).first().click();
    await expect(zones.getByText("推定の根拠", { exact: true }).first()).toBeVisible();
    await expect(zones.getByText(/出所/).first()).toBeVisible();
    const loaded = await countReads();
    await selector.click();
    await expect(selector).toBeChecked();
    await expect(zones.getByRole("table")).toHaveCount(2);
    await expect(zones.getByText("推定の根拠", { exact: true })).toHaveCount(0);
    expect(await countReads() - loaded).toBeGreaterThan(1);
  }
});

test("the selected point and its list row use one match response", async ({ page }) => {
  test.setTimeout(60_000);
  const { id, sid } = await requestAccess(page);
  const headers = authorization({ aud: "tennis-web-api", sub: id, sid });
  const matchPath = `/v0/matches/m-${matchId}`;
  const response = await page.request.get(`${apiOrigin}${matchPath}`, { headers });
  expect(response.status()).toBe(200);
  const match: components["schemas"]["MatchDetail"] = await response.json();
  const point = match.points[0];
  if (!point) throw new Error("Configure a match with at least one point.");
  const pointPath = `${matchPath}/points/${point.id}`;
  expect((await page.request.get(`${apiOrigin}${pointPath}`, { headers })).status()).toBe(200);

  const countReads = async (path: string): Promise<number> => {
    const tally = await page.request.get(`${apiOrigin}/browser-fixture/match-requests`, { params: { path } });
    expect(tally.status()).toBe(200);
    return tally.json();
  };
  const matchReads = await countReads(matchPath);
  const pointReads = await countReads(pointPath);

  await page.goto(`${matchUrl}/points?point=${encodeURIComponent(point.id)}`);
  const details = page.getByRole("heading", { name: `ポイント ${point.index}`, exact: true });
  await expect(details).toBeVisible();
  const winner = point.winner ? new RegExp(`${point.winner.side}\\s*の得点`) : "勝敗不明";
  await expect(page.locator('button[aria-current="true"]')).toContainText(winner);
  await expect(details.locator("..")).toContainText(winner);
  expect(await countReads(matchPath)).toBe(matchReads + 1);
  expect(await countReads(pointPath)).toBe(pointReads);
});

test("a summary point opens and plays its consented video from the API host", async ({ page, request }, info) => {
  test.skip(!process.env.TENNIS_WEB_BROWSER_MEDIA_ROOT, "Set TENNIS_WEB_BROWSER_MEDIA_ROOT to test local point playback.");
  test.setTimeout(90_000);
  const { id, sid } = await requestAccess(page);
  const headers = authorization({ aud: "tennis-web-api", sub: id, sid });
  const apiMatch = `${apiOrigin}/v0/matches/m-${matchId}`;
  admin("media-consent", id, matchId, "grant", "--by", "browser-fixture");
  const response = await page.request.get(apiMatch, { headers });
  expect(response.status()).toBe(200);
  const match: components["schemas"]["MatchDetail"] = await response.json();
  const point = match.points.find((row) => row.media.videoAvailable && row.gameIndex !== null);
  if (!point) throw new Error("Register at least one point video linked from the summary.");
  const apiMedia = `${apiMatch}/points/${point.id}/media`;
  expect((await page.request.get(apiMedia)).status()).toBe(401);
  const mediaPath = `/api/matches/m-${matchId}/points/${point.id}/media`;
  expect((await request.get(mediaPath)).status()).toBe(401);

  await page.goto(matchUrl);
  const pointLink = page.getByRole("link", { name: new RegExp(`^ポイント${point.index}:`) });
  await expect(pointLink).toBeVisible();
  await page.screenshot({ path: info.outputPath("summary.png") });
  await page.getByRole("link", { name: "コート分析", exact: true }).click();
  await expect(page.getByRole("heading", { name: "コートで見る配球" })).toBeVisible();
  await page.screenshot({ path: info.outputPath("court.png") });
  await page.goto(matchUrl);
  await pointLink.click();
  await expect(page.getByRole("heading", { name: `ポイント ${point.index}`, exact: true })).toBeVisible();

  const issued = page.waitForResponse(`**${mediaPath}`);
  const stream = page.waitForResponse((video) => video.url().startsWith(`${apiOrigin}/media/v0/`));
  await page.getByRole("button", { name: "映像を読み込む" }).click();
  const playback = await issued;
  expect(playback.status()).toBe(200);
  expect(playback.headers()["cache-control"]).toMatch(/\bno-store\b/);
  const movie = await stream;
  expect([200, 206]).toContain(movie.status());
  const video = page.locator("video");
  await video.evaluate(async (element: HTMLVideoElement) => {
    element.muted = true;
    await element.play();
  });
  await expect.poll(() => video.evaluate((element: HTMLVideoElement) => element.currentTime)).toBeGreaterThan(0.15);
  await page.screenshot({ path: info.outputPath("point.png") });

  admin("media-consent", id, matchId, "withdraw", "--by", "browser-fixture");
  expect((await page.request.get(movie.url(), { headers: { Range: "bytes=0-15" } })).status()).toBe(404);
  expect((await page.request.get(playback.url())).status()).toBe(404);
});
