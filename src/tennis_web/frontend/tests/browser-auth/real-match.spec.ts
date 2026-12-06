import { expect, test } from "@playwright/test";

import type { components } from "../../src/lib/contract/openapi.generated";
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

test("a summary point opens and plays its consented video from the API host", async ({ page }, info) => {
  test.skip(!process.env.TENNIS_WEB_BROWSER_MEDIA_ROOT, "Set TENNIS_WEB_BROWSER_MEDIA_ROOT to test local V6 playback.");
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

  const issued = page.waitForResponse(`**/api/matches/m-${matchId}/points/${point.id}/media`);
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
