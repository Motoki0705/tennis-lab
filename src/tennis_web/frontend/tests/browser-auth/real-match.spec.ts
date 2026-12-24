import { expect, test } from "@playwright/test";

import type { components } from "../../src/lib/contract/openapi.generated";
import copy from "../../src/lib/contract/statistics-ja.json";
import { PROXY_CONTROL, PROXY_ORIGIN } from "./app-servers";
import { admin, apiOrigin, authorization, matchId, matchUrl, requestAccess } from "./fixture";

test("an approved player can retry the same match after the API goes offline", async ({ page }, info) => {
  await requestAccess(page);
  await page.goto(matchUrl);
  const summary = page.getByTestId("data-notes");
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
  await requestAccess(page);
  const setStale = (enabled: boolean) => page.request.post(`${apiOrigin}/browser-fixture/metrics-stale`, {
    params: { match_id: matchId, enabled },
  });
  expect((await setStale(true)).status()).toBe(200);
  try {
    await page.goto(matchUrl);
    await expect(page.getByRole("heading", { name: "試合の集計を更新する必要があります" })).toBeVisible();
    await expect(page.getByTestId("data-notes")).toBeHidden();
  } finally {
    expect((await setStale(false)).status()).toBe(200);
  }
  await page.getByRole("button", { name: "再試行", exact: true }).click();
  await expect(page.getByTestId("data-notes")).toBeVisible();
});

type Detail = components["schemas"]["MatchDetail"];

/** Every metric has its Japanese name, and each number says how many of its inputs were estimated. */
function checkSavedMetrics(match: Detail) {
  const metrics = new Set(match.metricDefinitions.map(({ id }) => id.replace(/:match$/, "")));
  expect([...metrics].filter((metric) => !Object.hasOwn(copy.metrics, metric))).toEqual([]);

  const best = match.source.estimationMode === "best_estimate";
  const mismatches: string[] = [];
  let estimated = 0;
  for (const { evidence } of match.metrics) {
    if (!evidence) throw new Error("Expected saved metric evidence.");
    const groups = evidence.estimatedInputBreakdown;
    if (best ? !Array.isArray(groups) : groups !== undefined) mismatches.push(evidence.snapshotId);
    if ((groups ?? []).reduce((n, g) => n + g.count, 0) !== evidence.estimatedInputCount) mismatches.push(evidence.snapshotId);
    estimated += evidence.estimatedInputCount;
  }
  expect(mismatches).toEqual([]);
  if (best) expect(estimated).toBeGreaterThan(0);
  for (const ending of match.pointEndings.causes) {
    for (const side of ["A", "B"] as const) {
      const cell = match.metrics.find((m) => m.metricId === "point.terminal_cause_count" && m.side === side
        && m.evidence?.filters.terminal_cause === ending.cause);
      expect(ending.estimatedInputCount[side]).toBe(cell?.evidence?.estimatedInputCount);
      expect(ending.estimatedInputBreakdown?.[side]).toEqual(cell?.evidence?.estimatedInputBreakdown);
    }
  }
}

test("saved metrics all have Japanese copy, and the page shows none of the internal detail", async ({ page }) => {
  const { id, sid } = await requestAccess(page);
  const headers = authorization({ aud: "tennis-web-api", sub: id, sid });
  const route = `${apiOrigin}/v0/matches/m-${matchId}`;
  const response = await page.request.get(route, { headers, params: { view: "full", estimationMode: "best_estimate" } });
  expect(response.status()).toBe(200);
  const match: Detail = await response.json();
  checkSavedMetrics(match);
  if (match.bestEstimateAvailable) {
    const strict = await page.request.get(route, { headers, params: { view: "full", estimationMode: "strict" } });
    expect(strict.status()).toBe(200);
    const unfilled: Detail = await strict.json();
    expect(unfilled.source.estimationMode).toBe("strict");
    checkSavedMetrics(unfilled);
  }

  const [player] = match.players;
  await page.goto(`${matchUrl}?player=${encodeURIComponent(player.id)}`);
  const main = page.getByRole("main");
  await expect(main.getByRole("heading", { name: "キー数値" })).toBeVisible();
  // One disclosure about the data, at the end; no estimate selector, evidence or hold codes.
  await expect(main.getByTestId("data-notes")).toHaveCount(1);
  await expect(main.getByRole("radio", { name: "strict", exact: true })).toHaveCount(0);
  for (const hidden of ["推定の根拠", "厳格な集計の範囲", "集計の詳細", "算出不可", "矛盾"]) {
    await expect(main.getByText(hidden)).toHaveCount(0);
  }
  await expect(main).not.toContainText(/error_assessment_undetermined|point_won|human_review_conflict|definitionVersion/);
  await expect(main.getByText("この試合は推定で補った集計がないため", { exact: false })).toHaveCount(match.bestEstimateAvailable ? 0 : 1);
});

test("an approved player sees their serves by court side from the API", async ({ page }) => {
  const { id, sid } = await requestAccess(page);
  const headers = authorization({ aud: "tennis-web-api", sub: id, sid });
  const serveUrl = `${apiOrigin}/v0/matches/m-${matchId}/serves`;
  const response = await page.request.get(serveUrl, { headers, params: { estimationMode: "best_estimate" } });
  expect(response.status()).toBe(200);
  const analysis: components["schemas"]["ServeAnalysis"] = await response.json();
  const server = analysis.serves.find(({ practicalPopulation }) => practicalPopulation?.playerId)?.practicalPopulation?.playerId;
  expect(server).toBeTruthy();

  await page.goto(`${matchUrl}?player=${encodeURIComponent(server!)}`);
  const section = page.getByRole("region", { name: "サーブ" });
  await expect(section.locator("[data-serve-side]").first()).toContainText(/デュースサイド|アドサイド/);
  // The section's own serves are on the stage: chosen by side, the stage shows that side.
  await page.getByRole("navigation", { name: "節へ移動" }).getByRole("button", { name: "サーブ", exact: true }).click();
  const stage = page.getByTestId("stage");
  await expect(stage).toHaveAttribute("data-stage-scene", `serve:${server}:all`);
  const side = section.locator("[data-serve-side]").first();
  await side.click();
  await expect(stage).toHaveAttribute("data-stage-scene", `serve:${server}:${await side.getAttribute("data-serve-side")}`);
});

test("the header follows the detail when the summary endpoint has a different generation", async ({ page }) => {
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
    const main = page.getByRole("main");
    await expect(main.getByRole("heading", { level: 1, name: summary.title })).toBeVisible();
    await expect(main.getByText(earlier.title).filter({ visible: true })).toHaveCount(0);
    await expect(main.getByText("98765", { exact: true }).filter({ visible: true })).toHaveCount(0);
  } finally {
    expect((await setSummary()).status()).toBe(200);
  }
});

test("the match page reads every position page once with the rest of the match", async ({ page }) => {
  await requestAccess(page);
  const path = `/v0/matches/m-${matchId}/positions`;
  const countReads = async () => {
    const response = await page.request.get(`${apiOrigin}/browser-fixture/match-requests`, { params: { path } });
    return await response.json() as number;
  };
  const before = await countReads();
  await page.goto(matchUrl);
  await expect(page.getByTestId("data-notes")).toBeVisible();
  // The positions feed the formation section.
  const loaded = await countReads();
  expect(loaded - before).toBeGreaterThan(1);
  // Switching players reads nothing more.
  const chooser = page.getByRole("region", { name: "誰の振り返りをしますか？" });
  if (await chooser.count()) await chooser.getByRole("button").first().click();
  await expect(page.getByRole("heading", { name: "配置と打球", exact: true })).toBeVisible();
  const switcher = page.getByRole("radiogroup", { name: "振り返る選手" });
  await switcher.getByRole("radio").nth(2).click();
  await expect(switcher.getByRole("radio").nth(2)).toBeChecked();
  expect(await countReads()).toBe(loaded);
});

test("a point in the URL opens in the drawer from the one match response", async ({ page }) => {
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

  await page.goto(`${matchUrl}?point=${encodeURIComponent(point.id)}`);
  const drawer = page.getByTestId("point-drawer");
  await expect(drawer.getByRole("heading", { name: `ポイント ${point.index}`, exact: true })).toBeVisible();
  await expect(drawer).toContainText(point.winner ? new RegExp(`${point.winner.side}\\s*の得点`) : "勝敗不明");
  expect(await countReads(matchPath)).toBe(matchReads + 1);
  expect(await countReads(pointPath)).toBe(pointReads);
});

test("a point is played in 3D from the stored motion, which only an approved player can read", async ({ page, request }) => {
  const { id, sid } = await requestAccess(page);
  const headers = authorization({ aud: "tennis-web-api", sub: id, sid });
  const apiMatch = `${apiOrigin}/v0/matches/m-${matchId}`;
  const match: components["schemas"]["MatchDetail"] = await (await page.request.get(apiMatch, { headers })).json();
  const point = match.points[0];
  const stored = await page.request.get(`${apiMatch}/points/${point.id}/motion`, { headers });
  expect(stored.status()).toBe(200);
  const { missingReason }: components["schemas"]["PointMotion"] = await stored.json();

  const route = `/api/matches/m-${matchId}/points/${point.id}/motion?generation=${encodeURIComponent(match.source.generation!)}`;
  expect((await request.get(route)).status()).toBe(401);
  const shown = await page.request.get(route);
  expect(shown.status()).toBe(200);
  expect(shown.headers()["cache-control"]).toMatch(/\bno-store\b/);
  expect((await page.request.get(route.replace(/generation=.*/, "generation=another"))).status()).toBe(409);

  await page.goto(`${matchUrl}?point=${encodeURIComponent(point.id)}`);
  const stage = page.getByTestId("stage");
  await expect(stage).toHaveAttribute("data-stage-phase", "ready");
  if (missingReason === null) await expect(page.getByTestId("replay-controls")).toBeVisible();
  else await expect(stage.getByRole("status")).toContainText("3Dの動きがありません。");
});

test("a player's swings of a stroke are read under the same rules as a point's motion", async ({ page, request }) => {
  const { id, sid } = await requestAccess(page);
  const headers = authorization({ aud: "tennis-web-api", sub: id, sid });
  const match: components["schemas"]["MatchDetail"] = await (await page.request.get(`${apiOrigin}/v0/matches/m-${matchId}`, { headers })).json();
  const [{ id: playerId }, generation] = [match.players[0], match.source.generation!];
  const asked = { generation, playerId, stroke: "forehand" };
  const route = (query: Record<string, string>) => `/api/matches/m-${matchId}/shot-motions?${new URLSearchParams(query)}`;
  const without = (key: keyof typeof asked) => Object.fromEntries(Object.entries(asked).filter(([name]) => name !== key));

  expect((await request.get(route(asked))).status()).toBe(401);
  const shown = await page.request.get(route(asked));
  expect(shown.status()).toBe(200);
  expect(shown.headers()["cache-control"]).toMatch(/\bno-store\b/);
  expect(await shown.json()).toMatchObject(asked);
  for (const [query, status] of [
    [{ ...asked, generation: "another" }, 409], [{ ...asked, playerId: "nobody" }, 404], [{ ...asked, stroke: "lob" }, 400],
    [without("generation"), 400], [without("playerId"), 400], [without("stroke"), 400],
  ] as const) expect((await page.request.get(route(query))).status(), JSON.stringify(query)).toBe(status);
});

test("a summary point opens and plays its consented video from the API host", async ({ page, request }, info) => {
  test.skip(!process.env.TENNIS_WEB_BROWSER_MEDIA_ROOT, "Set TENNIS_WEB_BROWSER_MEDIA_ROOT to test local point playback.");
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

  const [player] = match.players;
  await page.goto(`${matchUrl}?player=${encodeURIComponent(player.id)}`);
  const pointLink = page.getByRole("region", { name: "試合の流れ" }).getByRole("button", { name: new RegExp(`^ポイント${point.index}:`) });
  await expect(pointLink).toBeVisible();
  await page.screenshot({ path: info.outputPath("summary.png") });
  await pointLink.click();
  await expect(page.getByTestId("point-drawer").getByRole("heading", { name: `ポイント ${point.index}`, exact: true })).toBeVisible();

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
