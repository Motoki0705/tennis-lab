import assert from "node:assert/strict";
import test from "node:test";
import { renderToStaticMarkup } from "react-dom/server";

import { measureDomain, measureDomains, measureFootnote, MeasureStrip } from "../src/components/shots/measure-strip";
import { errorKindHelp, MissSummary, FEW_SHOTS, MISS_RATE_KIND_HELP, rateCountsText, SHOT_KIND_HELP } from "../src/components/shots/miss-summary";
import { shotPointHref } from "../src/components/shots/shot-list";
import { OutcomeResult, outcomeBasis } from "../src/components/shots/shot-outcome";
import { filterByResult, unattributedShots, unplacedShots } from "../src/components/shots/shot-screen";
import { TooltipProvider } from "../src/components/ui/tooltip";
import {
  ANALYSIS_STROKES,
  checkOutcome,
  CONTACT_ZONES,
  joinShotPages,
  OUTCOME_DEPENDENT_CONFIRMATION,
  OUTCOME_DEPENDENT_EXCLUSIONS,
  reasonLabel,
  rowsUnder,
  checkRowsAgainstCells,
  meanPopulation,
  ratePopulation,
  SHOT_ERRORS,
  shotConditionKey,
  shotConditions,
  shotMetricTable,
  shotOutcomeGroup,
  ZONE_RANGE,
  type ShotCell,
  type ShotCellSet,
  type ShotError,
} from "../src/lib/contract/shot-analysis";
import type {
  MatchDetail,
  MetricCell,
  MetricEvidence,
  MetricValue,
  ShotAnalysisOutcome,
  ShotAnalysisRow,
  ShotPage,
} from "../src/lib/contract/types";
import { cellOf, excludedSample, rateSample, unknownSample, type EvidenceBase } from "../src/lib/demo/analytics-rules";
import { demoMatches, demoShotPage } from "../src/lib/demo/generate";

const match = demoMatches()[0];
const page = (() => {
  const found = demoShotPage(match.id);
  assert.ok(found);
  return found;
})();

test("condition keys put the stroke before the zone, as the API writes them", () => {
  assert.equal(shotConditionKey({ stroke: "forehand" }), "stroke=forehand");
  assert.equal(shotConditionKey({ zone: "baseline" }), "zone=baseline");
  assert.equal(shotConditionKey({ zone: "baseline", stroke: "forehand" }), "stroke=forehand&zone=baseline");
  assert.throws(() => shotConditionKey({}), /needs a stroke, a zone or both/);
  assert.equal(shotConditions().length, 5 + 5 + 25);
});

test("contact zones follow contact_zone.v1: service line and baseline zones reach 1 m to each side", () => {
  const edges = CONTACT_ZONES.slice(1).map((z) => ZONE_RANGE[z].from);
  assert.deepEqual(edges.map((e) => Number(e.toFixed(3))), [5.4, 7.4, 10.885, 12.885]);
  for (let i = 1; i < CONTACT_ZONES.length; i += 1) {
    assert.equal(ZONE_RANGE[CONTACT_ZONES[i - 1]].to, ZONE_RANGE[CONTACT_ZONES[i]].from);
  }
  assert.equal(ZONE_RANGE.behind_baseline.to, Number.POSITIVE_INFINITY);
});

test("the metric table is absent for a generation without shot analysis", () => {
  const withoutShots = {
    metricDefinitions: match.metricDefinitions.filter((d) => !d.id.startsWith("shot.")),
    metrics: match.metrics.filter((c) => !c.metricId.startsWith("shot.")),
  };
  assert.equal(shotMetricTable(withoutShots), null);
});

test("the metric table holds every side and condition of the demo", () => {
  const table = shotMetricTable(match);
  assert.ok(table);
  for (const side of ["A", "B"] as const) {
    assert.equal(Object.keys(table[side]).length, shotConditions().length);
  }
});

test("a partial shot analysis fails instead of drawing empty charts", () => {
  const cells = match.metrics;
  const drop = cells.find((c) => c.metricId === "shot.out_wide_rate" && c.condition === "stroke=smash&zone=net_front");
  assert.ok(drop);
  assert.throws(() => shotMetricTable({ ...match, metrics: cells.filter((c) => c !== drop) }), /is missing/);
  assert.throws(() => shotMetricTable({ ...match, metrics: [...cells, drop] }), /Duplicate shot analysis cell/);
  const stray: MetricCell = { ...drop, condition: "stroke=serve_overhead" };
  assert.throws(() => shotMetricTable({ ...match, metrics: [...cells, stray] }), /Unexpected shot analysis cell/);
  const definitions = match.metricDefinitions.filter((d) => d.id !== "shot.mean_speed");
  assert.throws(() => shotMetricTable({ ...match, metricDefinitions: definitions }), /missing the definition shot.mean_speed/);
});

function pages(rows: ShotAnalysisRow[], size: number, overrides: Partial<ShotPage>[] = []): ShotPage[] {
  const out: ShotPage[] = [];
  for (let offset = 0; offset < rows.length; offset += size) {
    out.push({ ...page, shots: rows.slice(offset, offset + size), offset, limit: size, ...overrides[out.length] });
  }
  return out;
}

test("shot pages are joined in order and rejected when they disagree", () => {
  const rows = page.shots;
  const size = Math.ceil(rows.length / 3);
  const ok = pages(rows, size);
  assert.equal(ok.length, 3);
  assert.deepEqual(joinShotPages(ok).shots.map((s) => s.id), rows.map((s) => s.id));

  const changed = ok.map((p, i) => (i === 1 ? { ...p, generation: "other" } : p));
  assert.throws(() => joinShotPages(changed), /changed while they were read/);
  const recounted = ok.map((p, i) => (i === 1 ? { ...p, coverage: { ...p.coverage, volleyCenter: p.coverage.volleyCenter + 1 } } : p));
  assert.throws(() => joinShotPages(recounted), /changed while they were read/);
  assert.throws(() => joinShotPages([ok[0], ok[2]]), /does not follow/);
  assert.throws(() => joinShotPages(ok.slice(0, 2)), new RegExp(`Read ${2 * size} shots of ${rows.length}`));
  // The match-wide coverage the screens show counts the same rows.
  const coverage = { ...page.coverage, byZone: { ...page.coverage.byZone, baseline: page.coverage.byZone.baseline + 1 } };
  assert.throws(() => joinShotPages(ok.map((p) => ({ ...p, coverage }))), /The shot coverage counts \d+ shots in baseline, the rows \d+/);
  const unknown = { ...page.coverage, unknownStroke: page.coverage.unknownStroke + 2, unknownStrokeByReason: { ...page.coverage.unknownStrokeByReason, excluded_in_v4: 2 } };
  assert.doesNotThrow(() => joinShotPages(ok.map((p) => ({ ...p, coverage: unknown }))), "unknown strokes may include excluded shots");
  const repeated = ok.map((p, i) => (i === 2 ? { ...p, shots: [ok[0].shots[0], ...p.shots.slice(1)] } : p));
  assert.throws(() => joinShotPages(repeated), /repeat a shot/);
  assert.throws(() => joinShotPages([{ ...ok[0], zoneVersion: "contact_zone.v2" as "contact_zone.v1" }]), /Unsupported contact zone version/);
});

test("demo rows exclude serves and keep unknown strokes and centre volleys with a zone", () => {
  assert.ok(page.shots.every((s) => s.role !== "serve"));
  assert.ok(page.shots.some((s) => s.stroke === null));
  assert.ok(page.shots.some((s) => s.stroke === "volley_center"));
  const { coverage } = page;
  assert.equal(coverage.unknownStroke, page.shots.filter((s) => s.stroke === null).length);
  assert.equal(
    Object.values(coverage.byStroke).reduce((a, b) => a + b, 0) + coverage.unknownStroke + coverage.volleyCenter,
    coverage.analyzedShots,
  );
  assert.ok(page.shots.some((r) => r.zone !== null && r.contact === null));
  for (const row of page.shots) {
    if (row.zone === null) {
      assert.ok(row.zoneMissingReason, `${row.id} needs a reason for its missing zone`);
      continue;
    }
    if (row.contact === null) {
      // The zone comes from the distance to the net, which stays when the court end of the pair is unresolved.
      assert.equal(row.contactMissingReason, "team_end_unresolved", `${row.id} has a zone without a contact`);
      assert.ok(row.landing === null && row.trajectory === null);
      continue;
    }
    const y = Math.abs(row.contact.y);
    assert.ok(ZONE_RANGE[row.zone].from <= y && y < ZONE_RANGE[row.zone].to, `${row.id} at ${y} m is not in ${row.zone}`);
  }
});

test("demo rows and the point list describe the same shots", () => {
  const shots = new Map(match.points.flatMap((p) => p.shots.map((s) => [s.id, { ...s, pointId: p.id }])));
  for (const row of page.shots) {
    const shot = shots.get(row.id);
    assert.ok(shot);
    assert.equal(row.stroke, shot.stroke);
    assert.equal(row.pointId, shot.pointId);
  }
});

test("demo trajectories are continuous runs that never join across a gap", () => {
  const withTrajectory = page.shots.filter((s) => s.trajectory);
  assert.ok(withTrajectory.length > 0);
  assert.ok(page.shots.some((s) => s.trajectory === null && s.trajectoryMissingReason));
  assert.ok(withTrajectory.some((s) => (s.trajectory?.segments.length ?? 0) > 1));
  for (const row of withTrajectory) {
    for (const segment of row.trajectory?.segments ?? []) {
      assert.ok(segment.length >= 2);
      for (let i = 1; i < segment.length; i += 1) assert.ok(segment[i][0] > segment[i - 1][0]);
    }
  }
});

test("stroke cells leave out unknown strokes and centre volleys; zone cells keep them", () => {
  const table = shotMetricTable(match);
  assert.ok(table);
  // A mean adopts the measured shots of its condition, except those whose contact is not certain.
  const adopts = (cell: ShotCell, rows: ShotAnalysisRow[]) =>
    cell.evidence.denominator === rows.filter((r) => r.speedKmh !== null && r.outcome.holdReason !== "contact_not_certain").length;
  for (const side of ["A", "B"] as const) {
    for (const stroke of ANALYSIS_STROKES) {
      const rows = rowsUnder(page.shots, side, { stroke });
      assert.ok(rows.every((r) => r.stroke === stroke));
      assert.ok(adopts(table[side][`stroke=${stroke}`].speed, rows), `${side} ${stroke}`);
    }
    for (const zone of CONTACT_ZONES) assert.ok(adopts(table[side][`zone=${zone}`].speed, rowsUnder(page.shots, side, { zone })), `${side} ${zone}`);
  }
  // The zone cells hold shots the stroke cells cannot: unknown strokes and centre volleys.
  assert.ok(page.shots.some((s) => s.zone !== null && s.hitter.side !== null && (s.stroke === null || s.stroke === "volley_center")));
});

test("the demo shot cells exercise all four value kinds", () => {
  const kinds = new Set(match.metrics.filter((c) => c.metricId.startsWith("shot.")).map((c) => c.value.kind));
  assert.deepEqual([...kinds].sort(), ["confirmed", "interval", "reference", "unavailable"]);
});

/** A cell whose evidence counts `numerator` of `denominator` shots, with unknown and outcome-dependent ones held. */
function shotCell(value: MetricValue, numerator: number, denominator: number, unknownCount = 0, dependent = 0): ShotCell {
  const evidence: MetricEvidence = {
    snapshotId: "s",
    subjectType: "team",
    subjectId: "t",
    filters: {},
    binVersion: "contact_zone.v1",
    status: denominator === 0 ? "unavailable" : unknownCount > 0 ? "partial" : "complete",
    estimateKind: value.kind === "interval" ? "bounds" : value.kind === "confirmed" ? "exact" : value.kind,
    numerator,
    denominator,
    candidateCount: denominator + unknownCount + dependent,
    unknownCount,
    unknownByReason: unknownCount > 0 ? { immediate_result_unknown: unknownCount } : {},
    excludedByReason: dependent > 0 ? { [OUTCOME_DEPENDENT_CONFIRMATION]: dependent } : {},
    winnerSource: null,
  };
  return { value, evidence };
}

/** The text a reader sees, without the markup between its parts. */
const textOf = (html: string) => html.replace(/<[^>]+>/g, "");

function render(cells: ShotCellSet, rows: ShotAnalysisRow[]) {
  return renderToStaticMarkup(
    <TooltipProvider>
      <MissSummary cells={cells} rows={rows} color="blue" />
    </TooltipProvider>,
  );
}

const unavailable: MetricValue = { kind: "unavailable", reason: "excluded_in_v4, other_bin, serve_attempt" };
const errorsOf = (cell: ShotCell) => Object.fromEntries(SHOT_ERRORS.map((e) => [e, cell])) as ShotCellSet["errors"];

type Group = "legal" | ShotError | "ranged" | "held";
const GROUP_OUTCOME: Record<Group, ShotAnalysisOutcome> = {
  legal: { result: "legal", kind: "reference", source: "geometry_line_call_candidate", holdReason: null },
  net_error: { result: "net_error", kind: "reference", source: "geometry_line_call_candidate", holdReason: null },
  out_long: { result: "out_long", kind: "reference", source: "geometry_line_call_candidate", holdReason: null },
  out_wide: { result: "out_wide", kind: "reference", source: "geometry_line_call_candidate", holdReason: null },
  out_both: { result: "out_both", kind: "reference", source: "geometry_line_call_candidate", holdReason: null },
  ranged: { result: "legal", kind: "reference", source: "continued_play", holdReason: OUTCOME_DEPENDENT_CONFIRMATION },
  held: { result: null, kind: "unavailable", source: null, holdReason: "geometry_line_call_uncertain" },
};

/** Rows under one condition with the given number of each outcome; `confirmed` makes every result a reviewed one. */
function rowsOf(groups: Partial<Record<Group, number>>, confirmed = false): ShotAnalysisRow[] {
  return Object.entries(groups).flatMap(([group, n]) =>
    Array.from({ length: n }, (_, i) => {
      const outcome = GROUP_OUTCOME[group as Group];
      const reviewed = confirmed && outcome.holdReason === null ? { kind: "confirmed" as const, source: "reviewed_terminal_cause" } : {};
      return { ...page.shots[0], id: `${group}-${i}`, outcome: { ...outcome, ...reviewed } };
    }),
  );
}

const BASE: EvidenceBase = { snapshotId: "s", subjectType: "team", subjectId: "t", filters: {}, binVersion: "contact_zone.v1", candidateCount: 0, winnerSource: null };

/**
 * The cells the analytics stores for `rows`, made by the demo's copy of its
 * rules: `uncertain` more shots might belong, and `outside` were left out of
 * the population.
 */
function cellsFor(rows: ShotAnalysisRow[], { uncertain = 0, outside = [] as string[] } = {}): ShotCellSet {
  const cell = (errors: readonly ShotError[]) =>
    cellOf(
      [
        ...rows.map((r) => rateSample(r.outcome, errors)),
        ...Array.from({ length: uncertain }, () => unknownSample("shot_team_unknown")),
        ...outside.map(excludedSample),
      ],
      true,
      BASE,
    );
  const miss = cell(SHOT_ERRORS);
  return { miss, errors: Object.fromEntries(SHOT_ERRORS.map((e) => [e, cell([e])])) as ShotCellSet["errors"], speed: miss, height: miss };
}

test("an unavailable miss rate says by counts why it is missing, with a dash, never zero", () => {
  const outside = ["excluded_in_v4", "other_bin", "serve_attempt"];
  const empty = render(cellsFor([], { outside }), []);
  assert.match(empty, /出せません/);
  assert.match(empty, /この条件の打球はありません/);
  // The API's codes also name every population left out, so they are not presented as the reason.
  assert.doesNotMatch(empty, /serve_attempt|サーブ|excluded_in_v4/);
  assert.doesNotMatch(empty, /0%/);
  assert.doesNotMatch(empty, /少数/);
  const held = rowsOf({ held: 4 });
  assert.match(textOf(render(cellsFor(held, { outside }), held)), /結果あり 0本（ミス 0・イン 0）／保留 4本/);
  // No row under the condition, but 7 shots might belong: the condition is not empty.
  const uncertain = textOf(render(cellsFor([], { uncertain: 7, outside }), []));
  assert.match(uncertain, /結果あり 0本（ミス 0・イン 0）／所属未確定 7本/);
  assert.doesNotMatch(uncertain, /この条件の打球はありません/);
});

test("each kind of miss rate states the shots it counted, ranged, held and might count", () => {
  // 8 counted (2 misses), 1 held under the condition and 2 more that might belong.
  const fewRows = rowsOf({ legal: 6, net_error: 1, out_long: 1, held: 1 });
  const few = render(cellsFor(fewRows, { uncertain: 2 }), fewRows);
  assert.ok(8 < FEW_SHOTS);
  assert.match(few, /参考/);
  assert.match(textOf(few), /結果あり 8本（ミス 2・イン 6）／保留 1本／所属未確定 2本/);
  assert.doesNotMatch(textOf(few), /範囲に使った/);
  assert.match(few, /少数/);

  // 21 counted (3 misses), 9 whose results move the rate between 3/30 and 12/30, 2 more held and 4 that might belong.
  const rangeRows = rowsOf({ legal: 18, net_error: 1, out_long: 1, out_wide: 1, ranged: 9, held: 2 });
  const html = render(cellsFor(rangeRows, { uncertain: 4 }), rangeRows);
  const range = textOf(html);
  assert.match(range, /10–40%/);
  assert.match(range, /結果あり 21本（ミス 3・イン 18）／範囲に使った 9本／保留 2本／所属未確定 4本/);
  assert.match(range, /範囲に使った9本がすべてインなら 10%、すべてミスなら 40%/);
  assert.doesNotMatch(range, /少数/);
  // Every breakdown value carries the count of its rows and its kind, and says how the same shots move its range.
  assert.match(html, /ミスの内訳（結果あり 21本のうち）/);
  assert.match(range, /内訳: 結果あり 21本のうち・範囲は同じ9本が1本もその種類でなければ下限、すべてその種類なら上限/);
  assert.equal(html.match(/>1本</g)?.length, 3);
  assert.equal(html.match(/>0本</g)?.length, 1);
  assert.equal(html.match(/role="img" aria-label="範囲"/g)?.length, SHOT_ERRORS.length);

  const exactRows = rowsOf({ legal: 20, net_error: 1 }, true);
  const exact = render(cellsFor(exactRows), exactRows);
  assert.match(exact, /確定/);
  assert.match(textOf(exact), /結果あり 21本（ミス 1・イン 20）/);
  assert.doesNotMatch(textOf(exact), /範囲に使った|保留|所属未確定/);
});

test("the shot screens read a range as the results of the ranged shots, not of points", () => {
  for (const help of [SHOT_KIND_HELP, MISS_RATE_KIND_HELP, ...SHOT_ERRORS.map(errorKindHelp)]) {
    assert.match(help.interval, /^「範囲に使った」打球の結果しだいで動く幅です/);
    assert.match(help.interval, /そのほかの保留と所属未確定の打球は、範囲にも入れていません/);
    for (const text of Object.values(help)) assert.doesNotMatch(text, /ポイント|勝敗/);
  }
});

test("a range says which end each rate takes: all misses for the miss rate, all of its kind for a kind of miss (#3614 round 3)", () => {
  // Ranged shots that are all side outs put the miss rate at its upper end, and the net error rate at its lower end.
  assert.match(MISS_RATE_KIND_HELP.interval, /下限はそれらがどれもミスでなかった場合、上限はすべてミスだった場合です/);
  assert.match(errorKindHelp("net_error").interval, /下限はそれらが1本もネットでなかった場合、上限はすべてネットだった場合です/);
  assert.match(errorKindHelp("out_wide").interval, /下限はそれらが1本もサイドアウトでなかった場合、上限はすべてサイドアウトだった場合です/);
  for (const error of SHOT_ERRORS) assert.doesNotMatch(errorKindHelp(error).interval, /上限はすべてミスだった場合/);
  // The legend explains both.
  assert.match(SHOT_KIND_HELP.interval, /ミス率の下限はそれらがどれもミスでなかった場合、上限はすべてミスだった場合です/);
  assert.match(SHOT_KIND_HELP.interval, /内訳では、下限はそれらが1本もその種類のミスでなかった場合、上限はすべてその種類のミスだった場合です/);
  // The numbers agree: 9 ranged shots that are all side outs give the side out rate its upper end and the net rate its lower one.
  const rows = rowsOf({ legal: 18, net_error: 1, out_long: 1, out_wide: 1, ranged: 9 });
  const cells = cellsFor(rows);
  const ends = (cell: ShotCell) => (cell.value.kind === "interval" ? [cell.value.low, cell.value.high] : null);
  assert.deepEqual(ends(cells.miss), [3 / 30, 12 / 30]);
  assert.deepEqual(ends(cells.errors.out_wide), [1 / 30, 10 / 30]);
  assert.deepEqual(ends(cells.errors.net_error), [1 / 30, 10 / 30]);
});

test("a mean says what its dots and its value each count", () => {
  const speeds = [100, 110, null, 120, 90];
  const mean = shotCell({ kind: "reference", value: 105, numerator: 3, denominator: 3, unresolved: 2 }, 3, 3, 2);
  assert.equal(measureFootnote(mean, speeds), "点: 測れた4本／平均: 採用3本・保留 2本");
  const none = shotCell({ kind: "unavailable", reason: "contact_not_certain" }, 0, 0, 2);
  assert.equal(measureFootnote(none, [100, 110]), "点: 測れた2本／平均: 採用0本・保留 2本");
  assert.equal(measureFootnote(shotCell(unavailable, 0, 0, 3), [null, null, null]), "点: 測れた0本／平均: 採用0本・保留 3本");
  assert.equal(measureFootnote(none, []), "この条件の打球は0本（所属未確定 2本）");
  assert.equal(measureFootnote(shotCell(unavailable, 0, 0), []), "この条件の打球はありません");
  const confirmed = shotCell({ kind: "confirmed", value: 105, numerator: 2, denominator: 2 }, 2, 2);
  assert.equal(measureFootnote(confirmed, [100, 110]), "点: 測れた2本／平均: 採用2本");
  // A mean adopts only shots of its condition, and holds every row it did not adopt.
  assert.throws(() => meanPopulation(mean, [100, null]), /adopts 3 of 2 rows and holds 2 shots/);
  assert.throws(() => meanPopulation(mean, [...speeds, 95]), /adopts 3 of 6 rows and holds 2 shots/);
  assert.deepEqual(meanPopulation(shotCell({ ...mean.value, unresolved: 5 } as MetricValue, 3, 3, 5), speeds), {
    plotted: 4,
    adopted: 3,
    held: 2,
    uncertain: 3,
  });
});

test("a mean may adopt shots the court cannot place, and the strip says so (#3614 round 2)", () => {
  // Ten heights adopted; one row has no court coordinates (its court end is unresolved), so nine can be drawn.
  const heights = [1.1, 1.2, 0.9, 1.0, 1.3, 0.8, 1.05, 1.15, 0.95, null];
  const adopted = shotCell({ kind: "confirmed", value: 1.062, numerator: 10, denominator: 10 }, 10, 10);
  assert.deepEqual(meanPopulation(adopted, heights), { plotted: 9, adopted: 10, held: 0, uncertain: 0 });
  assert.equal(measureFootnote(adopted, heights, 1), "点: 図に出せる9本（座標を出せない打球 1本）／平均: 採用10本");

  // The demo has such shots; every screen check passes on them and the stored means keep them.
  let unplacedAdopted = 0;
  for (const m of demoMatches()) {
    const rows = demoShotPage(m.id)?.shots ?? [];
    const table = shotMetricTable(m);
    assert.ok(table);
    assert.doesNotThrow(() => checkRowsAgainstCells(table, rows), m.id);
    for (const side of ["A", "B"] as const) {
      for (const condition of shotConditions()) {
        const under = rowsUnder(rows, side, condition);
        const { plotted, adopted: n } = meanPopulation(table[side][shotConditionKey(condition)].height, under.map((r) => r.contact?.heightM ?? null));
        if (n > plotted) unplacedAdopted += 1;
      }
    }
  }
  assert.ok(unplacedAdopted > 0);
  assert.ok(unplacedShots(page.shots) > 0);
});

test("a range counts its ranged shots from the rows, and stops when the cell excludes others (#3614 round 3, demo-001-p17-s4)", () => {
  const table = shotMetricTable(match);
  assert.ok(table);
  const row = page.shots.find((r) => r.id === "demo-001-p17-s4");
  assert.ok(row && row.hitter.side === "A" && row.stroke === "forehand");
  assert.equal(row.outcome.holdReason, "geometry_landing_outcome_dependent_missing");
  // Unchanged, the counts of every rate come from the rows and match the cell.
  const forehands = rowsUnder(page.shots, "A", { stroke: "forehand" });
  const cell = table.A["stroke=forehand"].miss;
  const population = ratePopulation(cell, forehands);
  assert.equal(population.ranged, forehands.filter((r) => OUTCOME_DEPENDENT_EXCLUSIONS.has(r.outcome.holdReason ?? "")).length);
  assert.equal(population.ranged + population.held + population.counted, forehands.length);
  assert.equal(population.ranged, Object.entries(cell.evidence.excludedByReason).reduce((a, [k, n]) => a + (OUTCOME_DEPENDENT_EXCLUSIONS.has(k) ? n : 0), 0));
  // The same row held as an uncertain line call instead: the counted rows still agree, the ranged ones do not.
  const changed = page.shots.map((r) => (r === row ? { ...r, outcome: { ...r.outcome, holdReason: "geometry_line_call_uncertain" } } : r));
  assert.throws(
    () => checkRowsAgainstCells(table, changed),
    /Shot rows disagree with the miss rate of side A under stroke=forehand: \d+ rows and \d+ cell exclusions held as geometry_landing_outcome_dependent_missing/,
  );
  // A held row of a reason the cell does not hold stops the screen too.
  const held = { ...forehands[0], id: "extra", outcome: { result: null, kind: "unavailable" as const, source: null, holdReason: "some_other_hold" } };
  assert.throws(() => ratePopulation(cell, [...forehands, held]), /1 rows held as some_other_hold, the cell holds 0 as unknown/);
});

test("a mean adopts no speed the rows lack", () => {
  const table = shotMetricTable(match);
  assert.ok(table);
  const without = page.shots.map((r) => (r.hitter.side === "A" && r.stroke === "forehand" && r.speedKmh !== null ? { ...r, speedKmh: null } : r));
  assert.throws(() => checkRowsAgainstCells(table, without), /The mean speed of side A under stroke=forehand adopts \d+ speeds of 0 rows with one/);
});

/** Every `left: N%` of a rendered strip. */
const positions = (html: string) => [...html.matchAll(/left:([-\d.]+)%/g)].map((m) => Number(m[1]));

test("a stored mean beyond the drawable heights stays on the shared axis (#3614 round 3)", () => {
  // One height can be drawn (0.8 m); the other row has no court coordinates, but the stored mean adopted its 1.8 m.
  const rows = [
    { ...page.shots[0], id: "drawn", contact: { x: 0, y: -11, heightM: 0.8 } },
    { ...page.shots[0], id: "unplaced", contact: null, landing: null, trajectory: null },
  ];
  const mean = shotCell({ kind: "confirmed", value: 1.3, numerator: 2, denominator: 2 }, 2, 2);
  const cells: ShotCellSet = { miss: mean, errors: errorsOf(mean), speed: mean, height: mean };
  const heights = rows.map((r) => r.contact?.heightM ?? null);
  const strip = (domain: ReturnType<typeof measureDomain>) =>
    renderToStaticMarkup(
      <TooltipProvider>
        <MeasureStrip label="打点の高さ" unit="m" cell={mean} samples={heights} unplaced={1} domain={domain} color="blue" />
      </TooltipProvider>,
    );
  // An axis from the rows alone ends at 1 m: the mean would be drawn at 130%, so the strip refuses it.
  assert.deepEqual(measureDomain(heights, 0.5, 0), { min: 0, max: 1 });
  assert.throws(() => strip(measureDomain(heights, 0.5, 0)), /打点の高さ 1.3 is off the axis/);
  // The screens' axis holds the stored mean.
  const domain = measureDomains(rows, [cells]).height;
  assert.deepEqual(domain, { min: 0, max: 1.5 });
  const drawn = positions(strip(domain));
  assert.equal(drawn.length, 2);
  for (const left of drawn) assert.ok(left >= 0 && left <= 100, `${left}%`);

  // On both demo screens, every strip of every condition with more heights adopted than drawn stays on its axis.
  let checked = 0;
  for (const m of demoMatches()) {
    const shots = demoShotPage(m.id)?.shots ?? [];
    const table = shotMetricTable(m);
    assert.ok(table);
    const screens = [
      { parts: ANALYSIS_STROKES.map((stroke) => ({ stroke })) },
      { parts: CONTACT_ZONES.map((zone) => ({ zone })) },
    ];
    for (const { parts } of screens) {
      const domains = measureDomains(shots, (["A", "B"] as const).flatMap((side) => parts.map((p) => table[side][shotConditionKey(p)])));
      for (const side of ["A", "B"] as const) {
        for (const p of parts) {
          const set = table[side][shotConditionKey(p)];
          const under = rowsUnder(shots, side, p);
          const values = under.map((r) => r.contact?.heightM ?? null);
          if (set.height.evidence.denominator <= values.filter((v) => v !== null).length) continue;
          checked += 1;
          const html = renderToStaticMarkup(
            <TooltipProvider>
              <MeasureStrip label="打点の高さ" unit="m" cell={set.height} samples={values} domain={domains.height} color="blue" />
              <MeasureStrip label="球速" unit="kmh" cell={set.speed} samples={under.map((r) => r.speedKmh)} domain={domains.speed} color="blue" />
            </TooltipProvider>,
          );
          for (const left of positions(html)) assert.ok(left >= 0 && left <= 100, `${m.id} ${side} ${shotConditionKey(p)} ${left}%`);
        }
      }
    }
  }
  assert.ok(checked > 0);
});

test("the result filter groups shots as the miss rate counts them", () => {
  const rows = page.shots;
  const groups = ["miss", "legal", "unresolved"] as const;
  assert.equal(groups.reduce((n, g) => n + filterByResult(rows, g).length, 0), rows.length);
  // A result that only one outcome could have confirmed is shown but counted as unresolved.
  const held = rows.filter((r) => r.outcome.holdReason === OUTCOME_DEPENDENT_CONFIRMATION);
  assert.ok(held.length > 0 && held.every((r) => r.outcome.result !== null));
  assert.ok(held.every((r) => filterByResult([r], "unresolved").length === 1));

  // The filter counts are the rate's population, cell by cell, whatever the kind of the value.
  const table = shotMetricTable(match);
  assert.ok(table);
  for (const side of ["A", "B"] as const) {
    for (const condition of shotConditions()) {
      const selected = rowsUnder(rows, side, condition);
      const cell: ShotCell = table[side][shotConditionKey(condition)].miss;
      const { value, evidence } = cell;
      const unresolved = filterByResult(selected, "unresolved").length;
      assert.equal(evidence.denominator, selected.length - unresolved);
      assert.equal(evidence.numerator, filterByResult(selected, "miss").length);
      // Held shots include those that might belong to the condition, so there are at least as many as the rows show.
      if (value.kind === "reference" || value.kind === "interval") assert.ok(value.unresolved >= unresolved);
    }
  }
  assert.doesNotThrow(() => checkRowsAgainstCells(table, rows));
});

/** The demo cells with one cell replaced. */
function withCell(cell: MetricCell, replacement: MetricCell): Pick<MatchDetail, "metricDefinitions" | "metrics"> {
  return { metricDefinitions: match.metricDefinitions, metrics: match.metrics.map((c) => (c === cell ? replacement : c)) };
}

const RATE_IDS = [
  ["shot.miss_rate", "miss"],
  ["shot.net_error_rate", "net_error"],
  ["shot.out_long_rate", "out_long"],
  ["shot.out_wide_rate", "out_wide"],
  ["shot.out_both_rate", "out_both"],
] as const;

test("a range whose numerator disagrees with the rows stops the screen, even when its denominator agrees", () => {
  for (const [metricId, rate] of RATE_IDS) {
    // A range with counted shots: the evidence keeps its numerator although the value does not show it.
    const cell = match.metrics.find((c) => c.metricId === metricId && c.value.kind === "interval" && (c.evidence?.denominator ?? 0) > 0);
    assert.ok(cell && cell.evidence && cell.value.kind === "interval", metricId);
    const { numerator: n, denominator: d } = cell.evidence;
    const k = cell.value.unresolved - cell.evidence.unknownCount;
    // Shift the numerator by one and keep the range consistent with it, so only the rows can tell.
    const shifted = n < d ? n + 1 : n - 1;
    const replacement: MetricCell = {
      ...cell,
      value: { ...cell.value, low: shifted / (d + k), high: (shifted + k) / (d + k) },
      evidence: { ...cell.evidence, numerator: shifted },
    };
    const table = shotMetricTable(withCell(cell, replacement));
    assert.ok(table);
    assert.throws(
      () => checkRowsAgainstCells(table, page.shots),
      new RegExp(`Shot rows disagree with the ${rate} rate of side ${cell.side} under ${cell.condition?.replace(/[?&]/g, "\\$&")}`),
    );
  }
});

test("a cell whose value its evidence does not support is rejected", () => {
  const find = (kind: MetricValue["kind"], dependent: boolean) =>
    match.metrics.find(
      (c) =>
        c.metricId === "shot.miss_rate" &&
        c.value.kind === kind &&
        c.evidence !== null &&
        (c.evidence.excludedByReason[OUTCOME_DEPENDENT_CONFIRMATION] ?? 0) > 0 === dependent,
    );
  const unsupported = (cell: MetricCell | undefined, change: (cell: MetricCell) => MetricCell) => {
    assert.ok(cell);
    assert.throws(() => shotMetricTable(withCell(cell, change(cell))), /has a value that its evidence does not support/);
  };
  const interval = find("interval", true);
  assert.ok(interval?.evidence);
  const evidence = interval.evidence;
  // A range whose endpoints do not follow from the evidence's numerator.
  unsupported(interval, (c) => ({ ...c, evidence: { ...evidence, numerator: evidence.numerator + 1 } }));
  // Outcome-dependent shots make a range, never "unavailable", even when nothing was counted.
  unsupported(interval, (c) => ({ ...c, value: { kind: "unavailable", reason: OUTCOME_DEPENDENT_CONFIRMATION }, evidence: { ...evidence, numerator: 0, denominator: 0 } }));
  // A rate with unresolved shots is never confirmed.
  const reference = find("reference", false);
  const held = reference?.value;
  assert.ok(reference?.evidence && held?.kind === "reference");
  const { value, numerator, denominator } = held;
  unsupported(reference, (c) => ({ ...c, value: { kind: "confirmed", value, numerator, denominator }, evidence: { ...c.evidence!, unknownCount: 1 } }));
  // The unresolved shots of a value are the evidence's unknown and outcome-dependent ones.
  unsupported(reference, (c) => ({ ...c, value: { ...held, unresolved: held.unresolved + 1 } }));
  // A cell without evidence cannot be checked against the rows.
  assert.throws(() => shotMetricTable(withCell(reference, { ...reference, evidence: null })), /has no evidence/);
});

test("rows that disagree with the rates stop the screen instead of contradicting it", () => {
  const table = shotMetricTable(match);
  assert.ok(table);
  const counted = page.shots.findIndex((r) => r.hitter.side !== null && shotOutcomeGroup(r.outcome) === "legal");
  assert.ok(counted >= 0);
  const flipped = page.shots.map((r, i) => (i === counted ? { ...r, outcome: { ...r.outcome, result: "net_error" as const } } : r));
  assert.throws(() => checkRowsAgainstCells(table, flipped), /Shot rows disagree with the (miss|net_error) rate/);
  const dropped = page.shots.filter((_, i) => i !== counted);
  assert.throws(() => checkRowsAgainstCells(table, dropped), /Shot rows disagree/);
});

test("the five rates of a condition must count the same shots", () => {
  // A reference net error rate that holds one more unknown shot than its miss rate, consistent in itself.
  const cell = match.metrics.find((c) => c.metricId === "shot.net_error_rate" && c.value.kind === "reference" && c.evidence !== null);
  assert.ok(cell?.evidence && cell.value.kind === "reference");
  const { evidence } = cell;
  const replacement: MetricCell = {
    ...cell,
    value: { ...cell.value, unresolved: cell.value.unresolved + 1 },
    evidence: {
      ...evidence,
      status: "partial",
      unknownCount: evidence.unknownCount + 1,
      unknownByReason: { ...evidence.unknownByReason, shot_team_unknown: (evidence.unknownByReason.shot_team_unknown ?? 0) + 1 },
    },
  };
  const table = shotMetricTable(withCell(cell, replacement));
  assert.ok(table);
  assert.throws(
    () => checkRowsAgainstCells(table, page.shots),
    new RegExp(`The net_error rate of side ${cell.side} under ${cell.condition?.replace(/[?&]/g, "\\$&")} counts other shots than its miss rate`),
  );
});

test("an unavailable rate keeps the shots that might belong (demo-001, A forehand at the net)", () => {
  const table = shotMetricTable(match);
  assert.ok(table);
  const condition = { stroke: "forehand", zone: "net_front" } as const;
  const cell = table.A[shotConditionKey(condition)].miss;
  const under = rowsUnder(page.shots, "A", condition);
  assert.equal(cell.value.kind, "unavailable");
  assert.equal(under.length, 0);
  assert.equal(rateCountsText(ratePopulation(cell, under)), "結果あり 0本（ミス 0・イン 0）／所属未確定 7本");
});

test("an estimated landing decides no demo outcome: a rally that went on stays one-sided (demo-001-p7-s2)", () => {
  const row = page.shots.find((r) => r.id === "demo-001-p7-s2");
  assert.equal(row?.landing?.source, "estimated");
  assert.deepEqual(row.outcome, { result: "legal", kind: "reference", source: "continued_play", holdReason: OUTCOME_DEPENDENT_CONFIRMATION });
  assert.equal(shotOutcomeGroup(row.outcome), "unresolved");
  for (const m of demoMatches()) {
    for (const r of demoShotPage(m.id)?.shots ?? []) {
      if (r.outcome.source !== "geometry_line_call_candidate") continue;
      // A row whose court end is unresolved hides its landing, observed or not.
      if (r.landing === null) assert.equal(r.landingMissingReason, "team_end_unresolved", r.id);
      else assert.equal(r.landing.source, "observed", r.id);
    }
  }
});

test("demo rates take their kind by the analytics' rule (#3590)", () => {
  const cellOf = (matchId: string, side: "A" | "B", condition: string) => {
    const cell = demoMatches()
      .find((m) => m.id === matchId)
      ?.metrics.find((c) => c.metricId === "shot.miss_rate" && c.side === side && c.condition === condition);
    assert.ok(cell?.evidence);
    return cell;
  };
  // One counted shot whose result is an automatic line call: a reference, not confirmed.
  const auto = cellOf("demo-001", "A", "stroke=volley_forehand&zone=service_line");
  assert.deepEqual(auto.value, { kind: "reference", value: 0, numerator: 0, denominator: 1, unresolved: 0 });
  assert.equal(auto.evidence?.estimateKind, "reference");
  // Two shots held only by outcome-dependent routes: the full range over them, not "unavailable".
  const held = cellOf("demo-002", "B", "stroke=volley_forehand&zone=service_line");
  assert.deepEqual(held.value, { kind: "interval", low: 0, high: 1, reference: null, denominator: 0, unresolved: 2 });
  assert.equal(held.evidence?.excludedByReason[OUTCOME_DEPENDENT_CONFIRMATION], 2);

  // The same two rules over every demo cell.
  for (const m of demoMatches()) {
    const rows = demoShotPage(m.id)?.shots ?? [];
    const table = shotMetricTable(m);
    assert.ok(table);
    for (const side of ["A", "B"] as const) {
      for (const condition of shotConditions()) {
        const value: MetricValue = table[side][shotConditionKey(condition)].miss.value;
        const under = rowsUnder(rows, side, condition);
        if (under.some((r) => OUTCOME_DEPENDENT_EXCLUSIONS.has(r.outcome.holdReason ?? ""))) assert.equal(value.kind, "interval");
        if (under.some((r) => shotOutcomeGroup(r.outcome) !== "unresolved" && r.outcome.kind === "reference")) assert.notEqual(value.kind, "confirmed");
      }
    }
  }
});

test("outcomes that break the contract are rejected when the pages are read", () => {
  const row = page.shots[0];
  const bad: ShotAnalysisOutcome[] = [
    { result: null, kind: "reference", source: null, holdReason: "immediate_result_unknown" },
    { result: null, kind: "unavailable", source: null, holdReason: null },
    { result: "legal", kind: "unavailable", source: null, holdReason: null },
    { result: "out_long", kind: "reference", source: null, holdReason: null },
    { result: "legal", kind: "confirmed", source: "reviewed_terminal_cause", holdReason: "immediate_result_unknown" },
  ];
  for (const outcome of bad) {
    assert.throws(() => checkOutcome({ id: row.id, outcome }), /inconsistent outcome/);
    assert.throws(() => joinShotPages([{ ...page, shots: [{ ...row, outcome }], total: 1 }]), /inconsistent outcome/);
  }
  const held: ShotAnalysisOutcome = { result: "legal", kind: "reference", source: "continued_play", holdReason: OUTCOME_DEPENDENT_CONFIRMATION };
  assert.doesNotThrow(() => checkOutcome({ id: row.id, outcome: held }));
  assert.equal(shotOutcomeGroup(held), "unresolved");
  assert.equal(shotOutcomeGroup({ ...held, holdReason: null }), "legal");
});

test("shots without a hitting pair count for neither pair, and both pairs hold them", () => {
  const rows = page.shots;
  const unattributed = rows.filter((r) => r.hitter.side === null);
  assert.equal(unattributedShots(rows), unattributed.length);
  assert.ok(unattributed.length > 0);
  for (const side of ["A", "B"] as const) assert.ok(rowsUnder(rows, side, {}).every((r) => r.hitter.side === side));
  const table = shotMetricTable(match);
  assert.ok(table);
  // Either pair might have hit it, so each pair's cell holds it in `unresolved`.
  assert.ok(unattributed.some((r) => r.stroke === "forehand"));
  for (const side of ["A", "B"] as const) {
    const miss: MetricValue = table[side]["stroke=forehand"].miss.value;
    assert.ok(miss.kind === "reference" || miss.kind === "interval", `${side} forehand is ${miss.kind}`);
    const own = rowsUnder(rows, side, { stroke: "forehand" }).filter((r) => shotOutcomeGroup(r.outcome) === "unresolved").length;
    assert.equal(miss.unresolved, own + unattributed.filter((r) => r.stroke === "forehand").length);
  }
});

test("a shot's result says whether a person confirmed it, and why a result is missing", () => {
  const html = (outcome: ShotAnalysisOutcome) => renderToStaticMarkup(<OutcomeResult outcome={outcome} />);
  assert.match(html({ result: "out_wide", kind: "confirmed", source: "reviewed_terminal_cause", holdReason: null }), /サイドアウト.*人が確認/);
  assert.match(html({ result: "legal", kind: "reference", source: "geometry_line_call_candidate", holdReason: null }), /イン.*参考/);
  assert.match(html({ result: null, kind: "unavailable", source: null, holdReason: "immediate_result_unknown" }), /結果不明.*判定なし/);

  assert.equal(outcomeBasis({ result: "legal", kind: "reference", source: "geometry_line_call_candidate", holdReason: null }), "判定: 着地点からの自動判定");
  assert.equal(
    outcomeBasis({ result: "legal", kind: "reference", source: "continued_play", holdReason: OUTCOME_DEPENDENT_CONFIRMATION }),
    "判定: 次の打球が続いた（ミス率では範囲に使う）",
  );
  assert.equal(
    outcomeBasis({ result: null, kind: "unavailable", source: null, holdReason: "geometry_landing_outcome_dependent_missing" }),
    "結果不明の理由: 着地点が見えていない（ミス率では範囲に使う）",
  );
  assert.equal(outcomeBasis({ result: null, kind: "unavailable", source: null, holdReason: "geometry_line_call_uncertain" }), "結果不明の理由: ラインぎわで判定できない");
  assert.match(outcomeBasis({ result: null, kind: "unavailable", source: null, holdReason: "some_new_reason" }), /結果不明の理由: some_new_reason/);
  assert.equal(reasonLabel("geometry_landing_outcome_dependent_missing"), "着地点が見えていない");
});

test("a shot links to its point with the shot selected, and an unlinked shot has no link", () => {
  assert.equal(shotPointHref("m-1", { id: "s-9", pointId: "p 3" }), "/matches/m-1/points?point=p+3&shot=s-9");
  assert.equal(shotPointHref("m-1", { id: "s-9", pointId: null }), null);
});

test("the demo match keeps the shot analysis out of the side comparison", () => {
  const detail: MatchDetail = match;
  assert.ok(detail.metrics.filter((c) => c.metricId.startsWith("shot.")).every((c) => c.condition !== null));
});
