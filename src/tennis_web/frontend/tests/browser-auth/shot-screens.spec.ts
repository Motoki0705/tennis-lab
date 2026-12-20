import { expect, test, type APIRequestContext } from "@playwright/test";
import type { MatchDetail, ShotAnalysisRow } from "../../src/lib/contract/types";

import { apiOrigin, authorization, matchId, matchUrl, requestAccess } from "./fixture";

const SCREENS = [
  { segment: "strokes", heading: "ショットの種類で比べる" },
  { segment: "zones", heading: "打った場所で比べる" },
] as const;
const VIEWPORTS = [
  { name: "pc", width: 1440, height: 900 },
  { name: "sp", width: 390, height: 844 },
] as const;

type Row = Pick<ShotAnalysisRow, "hitter" | "stroke" | "practicalPopulation" | "practicalZone" | "speedKmh" | "contact" | "practicalOutcome">;

/** Every row of `/shots`, read the way the screens read it. */
async function shotRows(request: APIRequestContext, headers: Record<string, string>): Promise<Row[]> {
  const rows: Row[] = [];
  for (let total = Infinity; rows.length < total; ) {
    const response = await request.get(`${apiOrigin}/v0/matches/m-${matchId}/shots?offset=${rows.length}&limit=100`, { headers });
    expect(response.status()).toBe(200);
    const page = (await response.json()) as { shots: Row[]; total: number };
    total = page.total;
    rows.push(...page.shots);
    if (page.shots.length === 0) break;
  }
  return rows;
}

test("the shot screens show the match's stored shot analysis, or say it has none", async ({ page }, info) => {
  // Four full renders of a real match, each reading every page of `/shots`.
  test.setTimeout(180_000);
  const { id, sid } = await requestAccess(page);
  // Pending access answers 403 on purpose, so errors count only once access is approved.
  const errors: string[] = [];
  page.on("console", (m) => {
    if (m.type() === "error") errors.push(m.text());
  });
  page.on("pageerror", (e) => errors.push(String(e)));
  const headers = authorization({ aud: "tennis-web-api", sub: id, sid });
  const response = await page.request.get(`${apiOrigin}/v0/matches/m-${matchId}`, { headers });
  expect(response.status()).toBe(200);
  const detail: MatchDetail = await response.json();
  const analysed = detail.metricDefinitions.some((d) => d.id === "shot.miss_rate");
  const rows = analysed ? await shotRows(page.request, headers) : [];
  const side = (row: Row) => row.practicalPopulation === undefined ? row.hitter.side : row.practicalPopulation?.side ?? null;
  const sideA = rows.filter((row) => side(row) === "A");
  const unattributed = rows.filter((row) => side(row) === null).length;

  for (const viewport of VIEWPORTS) {
    await page.setViewportSize(viewport);
    for (const screen of SCREENS) {
      const started = Date.now();
      await page.goto(`${matchUrl}/${screen.segment}`);
      console.log(`${viewport.name} ${screen.segment}: loaded in ${Date.now() - started} ms`);
      const main = page.getByRole("main");
      await expect(main.getByRole("heading", { name: screen.heading })).toBeVisible();
      if (!analysed) {
        await expect(page.getByText("この試合では、ショットの種類別・エリア別の集計がまだ作られていません。")).toBeVisible();
      } else {
        const coverage = main.locator("details").filter({ has: page.locator("summary").filter({ hasText: "試合全体のデータの範囲" }) });
        await coverage.locator("summary").click();
        await expect(coverage.getByText(`${unattributed}本（どちらのペアにも入れていません）`)).toBeVisible();
        if (screen.segment === "strokes") {
          const cards = main.getByRole("region", { name: "種類ごとの比較" }).getByRole("article");
          await expect(cards).toHaveCount(5);
          for (const card of await cards.all()) {
            await expect(card.getByRole("img", { name: /の着地点$/ })).toHaveCount(1);
          }
          await expect(main.getByRole("img", { name: /フォアの打った場所・通り道・着地点/ })).toBeVisible();
          const forehands = sideA.filter((r) => (r.practicalPopulation === undefined ? r.stroke : r.practicalPopulation?.stroke) === "forehand").length;
          await expect(main.getByRole("list", { name: "打球の一覧" }).getByRole("listitem")).toHaveCount(Math.min(forehands, 12));
        } else {
          await expect(main.getByRole("radiogroup", { name: "打った場所のエリア" }).getByRole("radio")).toHaveCount(5);
          const baseline = sideA.filter((r) => r.practicalZone === "baseline");
          await expect(main.getByRole("list", { name: "打球の一覧" }).getByRole("listitem")).toHaveCount(Math.min(baseline.length, 12));
          const counted = baseline.flatMap((row) => row.practicalOutcome ? [row.practicalOutcome.result] : []);
          const misses = counted.filter((result) => result !== "legal").length;
          const zoneRow = main.getByRole("radiogroup", { name: "エリアを選ぶ" }).getByRole("radio", { name: /^ベースライン付近/ });
          const rate = counted.length ? `${Math.round(100 * misses / counted.length)}%` : "—";
          const cell = detail.metrics.find((m) => m.metricId === "shot.miss_rate" && m.side === "A" && m.condition === "zone=baseline");
          expect(cell?.evidence).toBeTruthy();
          const estimated = cell!.evidence!.estimatedInputCount;
          await expect(zoneRow).toHaveText(`ベースライン付近${rate}${estimated ? "推定" : ""}`);
          await expect(zoneRow.getByText(rate, { exact: true })).toBeVisible();
          if (estimated) await expect(zoneRow.getByRole("img", { name: `推定で補った入力 ${estimated}件` })).toBeVisible();
          const baselineDetails = main.getByRole("region", { name: "ベースライン付近から打ったショット", exact: true });
          const disclosure = baselineDetails.locator("details").filter({ has: page.locator('dl[aria-label="ミスの内訳"]') });
          await expect(disclosure.locator("dl")).toBeHidden();
          await disclosure.locator("summary").click();
          await expect(disclosure.getByText(`${counted.length}件から計算（該当 ${misses}件）`)).toBeVisible();

          const measured = baseline.filter((r) => r.speedKmh !== null).length;
          const speed = main.getByRole("group", { name: "球速" });
          await speed.locator("summary").click();
          await expect(speed.getByText(new RegExp(`^点: 測れた${measured}本／平均: 採用`))).toBeVisible();
          const plotted = baseline.filter((r) => r.contact !== null && r.contact.heightM !== null).length;
          const unplaced = baseline.filter((r) => r.contact === null).length;
          const dots = unplaced > 0 ? `点: 図に出せる${plotted}本（座標を出せない打球 ${unplaced}本）` : `点: 測れた${plotted}本`;
          const height = main.getByRole("group", { name: "打点の高さ" });
          await height.locator("summary").click();
          await expect(height.getByText(dots, { exact: false })).toBeVisible();
        }
        // Every dot and mean line of the speed and height strips sits on the shared axis.
        const lefts = await main.locator("[role=group] [style*='left']").evaluateAll((els) => els.map((e) => parseFloat((e as HTMLElement).style.left)));
        console.log(`${viewport.name} ${screen.segment}: ${lefts.length} strip marks from ${Math.min(...lefts)}% to ${Math.max(...lefts)}%`);
        for (const left of lefts) expect(left >= 0 && left <= 100, `${left}%`).toBe(true);
        // Every listed shot says how its result was decided.
        for (const item of await main.getByRole("list", { name: "打球の一覧" }).getByRole("listitem").all()) {
          await expect(item.locator("[aria-description]")).toHaveCount(1);
        }
      }
      await page.waitForLoadState("networkidle");
      await page.screenshot({ path: info.outputPath(`${viewport.name}-${screen.segment}.png`), fullPage: true });
    }
  }
  expect(errors).toEqual([]);
});
