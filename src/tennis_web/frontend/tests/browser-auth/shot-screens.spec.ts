import { expect, test, type APIRequestContext } from "@playwright/test";

import { apiOrigin, authorization, matchId, matchUrl, requestAccess } from "./fixture";

const SCREENS = [
  { segment: "strokes", heading: "ショットの種類で比べる" },
  { segment: "zones", heading: "打った場所で比べる" },
] as const;
const VIEWPORTS = [
  { name: "pc", width: 1440, height: 900 },
  { name: "sp", width: 390, height: 844 },
] as const;

type Row = {
  hitter: { side: "A" | "B" | null };
  stroke: string | null;
  zone: string | null;
  speedKmh: number | null;
  contact: { heightM: number | null } | null;
  outcome: { result: string | null; holdReason: string | null };
};

/** Holds whose shots a range runs over, as `OUTCOME_DEPENDENT_EXCLUSIONS` of the contract. */
const RANGED = new Set(["outcome_dependent_confirmation", "serve_number_depends_on_own_result", "geometry_landing_outcome_dependent_missing"]);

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
  const detail = (await response.json()) as { metricDefinitions: { id: string }[] };
  const analysed = detail.metricDefinitions.some((d) => d.id === "shot.miss_rate");
  const rows = analysed ? await shotRows(page.request, headers) : [];
  const sideA = rows.filter((r) => r.hitter.side === "A");
  const unattributed = rows.filter((r) => r.hitter.side === null).length;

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
        // The counts on screen are the API's rows: the first pair's shots and those without a pair.
        await expect(main.getByText(new RegExp(`サーブ以外の打球 ${sideA.length}本のうち`))).toBeVisible();
        await expect(main.getByText(`打ったペアがわからない${unattributed}本は、どちらのペアにも入れていません。`)).toBeVisible();
        if (screen.segment === "strokes") {
          const cards = main.getByRole("region", { name: "種類ごとの比較" }).getByRole("article");
          await expect(cards).toHaveCount(5);
          for (const card of await cards.all()) {
            await expect(card.getByRole("heading")).toHaveText(/\d+本$/);
            await expect(card.getByRole("img", { name: /の着地点$/ })).toHaveCount(1);
          }
          await expect(main.getByRole("img", { name: /フォアの打った場所・通り道・着地点/ })).toBeVisible();
          const forehands = sideA.filter((r) => r.stroke === "forehand").length;
          await expect(main.getByRole("list", { name: "打球の一覧" }).getByRole("listitem")).toHaveCount(Math.min(forehands, 12));
        } else {
          await expect(main.getByRole("radiogroup", { name: "打った場所のエリア" }).getByRole("radio")).toHaveCount(5);
          const baseline = sideA.filter((r) => r.zone === "baseline");
          await expect(main.getByRole("list", { name: "打球の一覧" }).getByRole("listitem")).toHaveCount(Math.min(baseline.length, 12));
          // The zone row states the rate's population as the rows count it: results counted, misses, the shots a range
          // runs over and the other held shots; the shots that might belong come from the cell alone.
          const counted = baseline.filter((r) => r.outcome.result !== null && r.outcome.holdReason === null);
          const misses = counted.filter((r) => r.outcome.result !== "legal").length;
          const ranged = baseline.filter((r) => RANGED.has(r.outcome.holdReason ?? "")).length;
          const held = baseline.length - counted.length - ranged;
          const population =
            `結果あり ${counted.length}本（ミス ${misses}・イン ${counted.length - misses}）` +
            (ranged > 0 ? `／範囲に使った ${ranged}本` : "") +
            (held > 0 ? `／保留 ${held}本` : "");
          const zoneRow = main.getByRole("radiogroup", { name: "エリアを選ぶ" }).getByRole("radio", { name: /^ベースライン付近/ });
          console.log(`${viewport.name} baseline A: ${await zoneRow.textContent()}`);
          await expect(zoneRow).toContainText(population);
          // The speed strip draws every measured row; the height strip leaves out the rows without court
          // coordinates, which the stored mean may still adopt.
          const measured = baseline.filter((r) => r.speedKmh !== null).length;
          await expect(main.getByRole("group", { name: "球速" }).getByText(new RegExp(`^点: 測れた${measured}本／平均: 採用\\d+本`))).toBeVisible();
          const plotted = baseline.filter((r) => r.contact !== null && r.contact.heightM !== null).length;
          const unplaced = baseline.filter((r) => r.contact === null).length;
          const dots = unplaced > 0 ? `点: 図に出せる${plotted}本（座標を出せない打球 ${unplaced}本）` : `点: 測れた${plotted}本`;
          console.log(`${viewport.name} baseline A height: ${dots}`);
          await expect(main.getByRole("group", { name: "打点の高さ" }).getByText(new RegExp(`^${dots}／平均: 採用\\d+本`))).toBeVisible();
        }
        // Every dot and mean line of the speed and height strips sits on the shared axis.
        const lefts = await main.locator("[role=group] [style*='left']").evaluateAll((els) => els.map((e) => parseFloat((e as HTMLElement).style.left)));
        console.log(`${viewport.name} ${screen.segment}: ${lefts.length} strip marks from ${Math.min(...lefts)}% to ${Math.max(...lefts)}%`);
        for (const left of lefts) expect(left >= 0 && left <= 100, `${left}%`).toBe(true);
        // Every listed shot says how its result was decided.
        for (const item of await main.getByRole("list", { name: "打球の一覧" }).getByRole("listitem").all()) {
          await expect(item.getByText(/^(人が確認|参考|判定なし)$/)).toHaveCount(1);
        }
      }
      await page.waitForLoadState("networkidle");
      await page.screenshot({ path: info.outputPath(`${viewport.name}-${screen.segment}.png`), fullPage: true });
    }
  }
  expect(errors).toEqual([]);
});
