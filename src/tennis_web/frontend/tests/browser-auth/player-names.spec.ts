import { expect, test } from "@playwright/test";

import { keyNumbers, KEY_NUMBERS } from "../../src/lib/analysis/key-numbers";
import { shareText } from "../../src/lib/analysis/small-sample";
import type { MatchDetail } from "../../src/lib/contract/types";
import { adminCommands, apiOrigin, authorization, matchId, matchUrl, openMenu, requestAccess } from "./fixture";

test("registered names pick a player, every section follows, and the name is remembered", async ({ page }) => {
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
    const match = await get<MatchDetail>(`${route}?view=full&estimationMode=best_estimate`);
    expect(match.players.map(({ displayName }) => displayName)).toEqual(names);
    const [player] = match.players;
    const name = player.displayName;
    const main = page.getByRole("main");

    // No player in the URL and nothing remembered: the page asks.
    await page.goto(matchUrl);
    await page.evaluate(() => window.localStorage.clear());
    await page.reload();
    const chooser = main.getByRole("region", { name: "誰の振り返りをしますか？" });
    for (const displayName of names) await expect(chooser.getByRole("button", { name: new RegExp(displayName) })).toBeVisible();
    await chooser.getByRole("button", { name: new RegExp(name) }).click();
    await expect(page).toHaveURL(new RegExp(`[?&]player=${encodeURIComponent(player.id)}`));
    const switcher = page.getByRole("radiogroup", { name: "振り返る選手" });
    await expect(switcher.getByRole("radio", { name: new RegExp(name), checked: true })).toBeVisible();

    // The key numbers are the player's saved cells.
    const side = match.sides.find(({ players }) => players.some(({ id }) => id === player.id))?.id ?? null;
    const values = keyNumbers(match, player.id, side);
    for (const spec of KEY_NUMBERS) {
      const value = values[spec.id];
      const tile = main.locator(`[data-key-number="${spec.id}"]`);
      if (value === null) await expect(tile).toHaveCount(0);
      else await expect(tile).toContainText(shareText(value, spec.unit)!.text);
    }
    await expect(main.getByRole("heading", { name: "ショットと打った場所", exact: true })).toBeVisible();
    await expect(main.getByRole("heading", { name: "サーブ", exact: true })).toBeVisible();

    // A served point opens in the drawer with the server's registered name.
    const point = match.points.find(({ server }) => server?.playerId === player.id);
    expect(point).toBeDefined();
    await page.goto(`${matchUrl}?player=${encodeURIComponent(player.id)}&point=${encodeURIComponent(point!.id)}`);
    await expect(page.getByTestId("point-drawer")).toContainText(`サーブ ${name}`);

    // The next visit without a player opens on the remembered name.
    await page.goto(matchUrl);
    await expect(switcher.getByRole("radio", { name: new RegExp(name), checked: true })).toBeVisible();
    await openMenu(page);
    await expect(page.getByRole("navigation", { name: "サイドバー" }).locator(`a[href="${matchUrl}"]`)).toContainText(name);
  } finally {
    adminCommands(original.players.map(({ id }) => ["delete-player-name", id, "--match-id", matchId]));
  }
});
