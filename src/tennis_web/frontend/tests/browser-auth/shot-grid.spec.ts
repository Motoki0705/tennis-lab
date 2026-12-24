import { expect, test, type APIRequestContext } from "@playwright/test";

import { shareText } from "../../src/lib/analysis/small-sample";
import { playerSubject } from "../../src/lib/contract/metric-subject";
import { ANALYSIS_STROKES, CONTACT_ZONES, practicalOutcomeGroup, rowsUnder } from "../../src/lib/contract/shot-analysis";
import type { MatchDetail, ShotAnalysisRow } from "../../src/lib/contract/types";
import { apiOrigin, authorization, matchId, matchUrl, requestAccess } from "./fixture";

const VIEWPORTS = [
  { name: "pc", width: 1440, height: 900 },
  { name: "sp", width: 390, height: 844 },
] as const;

/** Every row of `/shots`, read the way the page reads it. */
async function shotRows(request: APIRequestContext, headers: Record<string, string>): Promise<ShotAnalysisRow[]> {
  const rows: ShotAnalysisRow[] = [];
  for (let total = Infinity; rows.length < total; ) {
    const response = await request.get(`${apiOrigin}/v0/matches/m-${matchId}/shots`, {
      headers, params: { offset: rows.length, limit: 100, estimationMode: "best_estimate" },
    });
    expect(response.status()).toBe(200);
    const page = (await response.json()) as { shots: ShotAnalysisRow[]; total: number };
    total = page.total;
    rows.push(...page.shots);
    if (page.shots.length === 0) break;
  }
  return rows;
}

test("the shot grid shows the player's stored shots by stroke and zone, or says there are none", async ({ page }, info) => {
  const { id, sid } = await requestAccess(page);
  // Pending access answers 403 on purpose, so errors count only once access is approved.
  const errors: string[] = [];
  page.on("console", (m) => {
    if (m.type() === "error") errors.push(m.text());
  });
  page.on("pageerror", (e) => errors.push(String(e)));
  const headers = authorization({ aud: "tennis-web-api", sub: id, sid });
  const response = await page.request.get(`${apiOrigin}/v0/matches/m-${matchId}`, { headers, params: { view: "full", estimationMode: "best_estimate" } });
  expect(response.status()).toBe(200);
  const detail: MatchDetail = await response.json();
  const analysed = detail.metricDefinitions.some((d) => d.id === "shot.miss_rate");
  const rows = analysed ? await shotRows(page.request, headers) : [];
  const [player] = detail.players;
  // The player's baseline forehands with a counted result, as the grid cell counts them.
  const cell = rowsUnder(rows, playerSubject(player.id), { stroke: "forehand", zone: "baseline" })
    .filter((row) => practicalOutcomeGroup(row.practicalOutcome) !== "unresolved");
  const misses = cell.filter((row) => practicalOutcomeGroup(row.practicalOutcome) === "miss").length;
  // The grid shows only the strokes and zones with a counted shot.
  const counted = (stroke?: (typeof ANALYSIS_STROKES)[number], zone?: (typeof CONTACT_ZONES)[number]) =>
    rowsUnder(rows, playerSubject(player.id), { stroke, zone }).some((row) => row.practicalZone !== null && practicalOutcomeGroup(row.practicalOutcome) !== "unresolved");
  const strokes = ANALYSIS_STROKES.filter((stroke) => CONTACT_ZONES.some((zone) => counted(stroke, zone)));
  const zones = CONTACT_ZONES.filter((zone) => ANALYSIS_STROKES.some((stroke) => counted(stroke, zone)));

  for (const viewport of VIEWPORTS) {
    await page.setViewportSize(viewport);
    const started = Date.now();
    await page.goto(`${matchUrl}?player=${encodeURIComponent(player.id)}`);
    console.log(`${viewport.name}: loaded in ${Date.now() - started} ms`);
    const section = page.getByRole("region", { name: "ショットと打った場所" });
    await expect(section).toBeVisible();
    if (!analysed) {
      await expect(section.getByText("この試合では、ショットの種類と打った場所の集計がまだ作られていません。")).toBeVisible();
    } else {
      const grid = section.getByRole("table");
      await expect(grid.getByRole("columnheader")).toHaveCount(strokes.length === 0 ? 0 : strokes.length + 1);
      await expect(grid.getByRole("rowheader")).toHaveCount(zones.length);
      const button = grid.locator('[data-grid-cell="forehand:baseline"]');
      const text = shareText({ n: cell.length, m: misses }, "本");
      if (text === null) {
        await expect(button).toHaveCount(0);
      } else {
        await expect(button).toContainText(text.text);
        await button.click();
        const chosen = section.getByTestId("part-row");
        await expect(chosen).toContainText(`${cell.length}本中ミス${misses}本`);
        await chosen.getByRole("button", { name: "ポイントで見る" }).click();
        const drawer = page.getByTestId("point-drawer");
        await expect(drawer.getByRole("list").getByRole("button")).toHaveCount(cell.filter((row) => row.pointId !== null).length);
        await page.keyboard.press("Escape");
        await expect(drawer).toBeHidden();
      }
    }
    await page.waitForLoadState("networkidle");
    await page.screenshot({ path: info.outputPath(`${viewport.name}-shots.png`), fullPage: true });
  }
  expect(errors).toEqual([]);
});
