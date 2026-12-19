import { expect, test } from "@playwright/test";

import type { MatchDetail, ServeAnalysis, ShotPage } from "../../src/lib/contract/types";
import { metricPresentation } from "../../src/lib/contract/statistics-copy";
import { metricText } from "../../src/lib/format";
import { adminCommands, apiOrigin, authorization, matchId, matchUrl, requestAccess } from "./fixture";

test("registered names select the same player's saved statistics across the match", async ({ page }) => {
  test.setTimeout(120_000);
  const { id, sid } = await requestAccess(page);
  const route = `${apiOrigin}/v0/matches/m-${matchId}`;
  const get = async <T,>(url: string): Promise<T> => {
    const response = await page.request.get(url, { headers: authorization({ aud: "tennis-web-api", sub: id, sid }) });
    expect(response.status()).toBe(200);
    return response.json();
  };
  const original = await get<MatchDetail>(route);
  expect(original.players).toHaveLength(4);
  const names = ["Player Alpha", "Player Beta", "Player Gamma", "Player Delta"];
  try {
    adminCommands(original.players.map(({ id }, index) => ["set-player-name", id, names[index], "--match-id", matchId]));
    const match = await get<MatchDetail>(route);
    expect(match.players.map(({ displayName }) => displayName)).toEqual(names);
    const [player] = match.players;
    const name = player.displayName;
    const playerOption = `player:${player.id}`;
    const choose = () => page.getByRole("combobox", { name: "選手", exact: true }).selectOption(playerOption);
    const main = page.getByRole("main");

    await page.goto(matchUrl);
    await main.getByText("選手別に比べる", { exact: true }).click();
    const comparison = main.getByRole("table", { name: "選手別の統計" });
    for (const displayName of names) await expect(comparison.getByRole("columnheader", { name: displayName })).toBeVisible();
    for (const metricId of ["game.service_win_rate", "score.break_point_saved_rate"]) {
      const { label } = metricPresentation(metricId);
      const values = match.players.map(({ id }) => match.metrics.find((cell) => cell.metricId === metricId && cell.playerId === id));
      expect(values.every((cell) => cell !== undefined)).toBe(true);
      const cells = comparison.getByRole("row", { name: new RegExp(`^${label}`) }).getByRole("cell");
      await expect(cells).toHaveCount(names.length);
      for (const [index, cell] of values.entries()) {
        const value = cell!.value;
        await expect(cells.nth(index)).toContainText(value.kind === "unavailable" ? "算出不可" : metricText(value, "ratio"));
      }
    }
    await expect(comparison.getByRole("row", { name: /原因別の失点数.*ダブルフォルト/ })).toBeVisible();
    await expect(page.getByRole("navigation", { name: "サイドバー" }).locator(`a[href="${matchUrl}"]`)).toContainText(name);

    await page.goto(`${matchUrl}/court`);
    await choose();
    await expect(main.getByRole("img", { name: `${name}の着地点` })).toBeVisible();
    const shotCount = match.points.flatMap(({ shots }) => shots).filter(({ hitter }) => hitter.playerId === player.id).length;
    await expect(main.getByText("表示中の打球", { exact: true }).locator("..")).toContainText(new RegExp(`${shotCount}\\s*本`));
    await main.getByText("条件別の得点・ミス率", { exact: true }).click();
    await expect(main.getByRole("combobox", { name: "指標", exact: true })).toBeVisible();

    const playerShots = await get<ShotPage>(`${route}/shots?playerId=${encodeURIComponent(player.id)}&limit=500`);
    await page.goto(`${matchUrl}/strokes`);
    await choose();
    await expect(main.getByRole("img", { name: `${name}のフォアの打った場所・通り道・着地点` })).toBeVisible();
    const forehands = playerShots.shots.filter(({ stroke }) => stroke === "forehand").length;
    await expect(main.getByRole("list", { name: "打球の一覧" }).getByRole("listitem")).toHaveCount(Math.min(forehands, 12));

    await page.goto(`${matchUrl}/zones`);
    await choose();
    await expect(main.getByRole("img", { name: new RegExp(`^${name}が`) })).toBeVisible();
    await main.getByRole("combobox", { name: "ショットの種類" }).selectOption("forehand");
    const baselineForehands = playerShots.shots.filter(({ stroke, practicalZone }) => stroke === "forehand" && practicalZone === "baseline").length;
    await expect(main.getByRole("list", { name: "打球の一覧" }).getByRole("listitem")).toHaveCount(Math.min(baselineForehands, 12));

    const serve = await get<ServeAnalysis>(`${route}/serves`);
    const serves = serve.serves.filter(({ playerId }) => playerId === player.id);
    expect(serves.length).toBeGreaterThan(0);
    await page.goto(`${matchUrl}/serve`);
    await choose();
    await expect(main.getByText(`サーブ一覧（${serves.length}本）`, { exact: true })).toBeVisible();
    await expect(main.getByRole("region", { name: "サイドと得失点で比べる" }).getByRole("article")).toHaveCount(4);

    await page.goto(`${matchUrl}/positions`);
    await main.getByRole("combobox", { name: "集計対象" }).selectOption(playerOption);
    const zones = main.getByRole("table", { name: `${name}のエリア別の位置割合` });
    const zone = match.metrics.find((cell) => cell.playerId === player.id && cell.metricId === "position.zone_share"
      && cell.condition === "phase=serve_contact&outcome=won&zone=net_to_service_line");
    expect(zone).toBeDefined();
    const rate = zones.getByRole("row", { name: /ネット〜サービスライン/ }).getByRole("cell").first();
    await expect(rate).toHaveText(metricText(zone!.value, "ratio") + (zone!.evidence?.estimatedInputCount ? "推定" : ""));

    const point = match.points.find(({ server }) => server?.playerId === player.id);
    expect(point).toBeDefined();
    await page.goto(`${matchUrl}/points?point=${point!.id}`);
    await expect(main.getByText(new RegExp(`サーブ ${name}`))).toBeVisible();
  } finally {
    adminCommands(original.players.map(({ id }) => ["delete-player-name", id, "--match-id", matchId]));
  }
});
