import { expect, test } from "@playwright/test";

import { apiOrigin, authorization, matchId, matchUrl, requestAccess } from "./fixture";

const SCREENS = [
  { segment: "strokes", heading: "ショットの種類で比べる" },
  { segment: "zones", heading: "打った場所で比べる" },
] as const;
const VIEWPORTS = [
  { name: "pc", width: 1440, height: 900 },
  { name: "sp", width: 390, height: 844 },
] as const;

test("the shot screens show the match's stored shot analysis, or say it has none", async ({ page }, info) => {
  const { id, sid } = await requestAccess(page);
  // Pending access answers 403 on purpose, so errors count only once access is approved.
  const errors: string[] = [];
  page.on("console", (m) => {
    if (m.type() === "error") errors.push(m.text());
  });
  page.on("pageerror", (e) => errors.push(String(e)));
  const response = await page.request.get(`${apiOrigin}/v0/matches/m-${matchId}`, {
    headers: authorization({ aud: "tennis-web-api", sub: id, sid }),
  });
  expect(response.status()).toBe(200);
  const detail = (await response.json()) as { metricDefinitions: { id: string }[] };
  const analysed = detail.metricDefinitions.some((d) => d.id === "shot.miss_rate");

  for (const viewport of VIEWPORTS) {
    await page.setViewportSize(viewport);
    for (const screen of SCREENS) {
      await page.goto(`${matchUrl}/${screen.segment}`);
      await expect(page.getByRole("heading", { name: screen.heading })).toBeVisible();
      if (!analysed) {
        await expect(page.getByText("この試合では、ショットの種類別・エリア別の集計がまだ作られていません。")).toBeVisible();
      } else if (screen.segment === "strokes") {
        const cards = page.getByRole("region", { name: "種類ごとの比較" }).getByRole("article");
        await expect(cards).toHaveCount(5);
        for (const card of await cards.all()) await expect(card.getByRole("heading")).toHaveText(/\d+本$/);
      } else {
        await expect(page.getByRole("radiogroup", { name: "打った場所のエリア" }).getByRole("radio")).toHaveCount(5);
      }
      await page.waitForLoadState("networkidle");
      await page.screenshot({ path: info.outputPath(`${viewport.name}-${screen.segment}.png`), fullPage: true });
    }
  }
  expect(errors).toEqual([]);
});
