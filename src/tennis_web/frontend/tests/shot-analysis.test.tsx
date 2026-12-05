import assert from "node:assert/strict";
import test from "node:test";
import { renderToStaticMarkup } from "react-dom/server";

import { measureFootnote } from "../src/components/shots/measure-strip";
import { MissSummary, FEW_SHOTS, SHOT_KIND_HELP } from "../src/components/shots/miss-summary";
import { shotPointHref } from "../src/components/shots/shot-list";
import { OutcomeResult, outcomeBasis } from "../src/components/shots/shot-outcome";
import { filterByResult, unattributedShots } from "../src/components/shots/shot-screen";
import { TooltipProvider } from "../src/components/ui/tooltip";
import {
  ANALYSIS_STROKES,
  checkOutcome,
  CONTACT_ZONES,
  joinShotPages,
  OUTCOME_DEPENDENT_CONFIRMATION,
  reasonLabel,
  rowsUnder,
  checkRowsAgainstCells,
  meanPopulation,
  SHOT_ERRORS,
  shotConditionKey,
  shotConditions,
  shotMetricTable,
  shotOutcomeGroup,
  ZONE_RANGE,
  type ShotCell,
  type ShotCellSet,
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
  const rows = page.shots.slice(0, 7);
  const total = { total: rows.length };
  const ok = pages(rows, 3).map((p) => ({ ...p, ...total }));
  assert.deepEqual(joinShotPages(ok).shots.map((s) => s.id), rows.map((s) => s.id));

  const changed = ok.map((p, i) => (i === 1 ? { ...p, generation: "other" } : p));
  assert.throws(() => joinShotPages(changed), /changed while they were read/);
  assert.throws(() => joinShotPages([ok[0], ok[2]]), /does not follow/);
  assert.throws(() => joinShotPages(ok.slice(0, 2)), /Read 6 shots of 7/);
  const repeated = ok.map((p, i) => (i === 2 ? { ...p, shots: [ok[0].shots[0]] } : p));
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
  for (const row of page.shots) {
    if (row.zone === null) {
      assert.ok(row.zoneMissingReason, `${row.id} needs a reason for its missing zone`);
      continue;
    }
    assert.ok(row.contact);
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

/** Placeholder rows: the summary only counts the rows under its condition. */
const someRows = (n: number) => page.shots.slice(0, n);

function render(cells: ShotCellSet, rows: ShotAnalysisRow[]) {
  return renderToStaticMarkup(
    <TooltipProvider>
      <MissSummary cells={cells} rows={rows} color="blue" />
    </TooltipProvider>,
  );
}

const unavailable: MetricValue = { kind: "unavailable", reason: "excluded_in_v4, other_bin, serve_attempt" };
const errorsOf = (cell: ShotCell) => Object.fromEntries(SHOT_ERRORS.map((e) => [e, cell])) as ShotCellSet["errors"];

test("an unavailable miss rate says by counts why it is missing, with a dash, never zero", () => {
  const none = shotCell(unavailable, 0, 0);
  const cells: ShotCellSet = { miss: none, errors: errorsOf(none), speed: none, height: none };
  const empty = render(cells, []);
  assert.match(empty, /出せません/);
  assert.match(empty, /この条件の打球はありません/);
  // The API's codes also name every population left out, so they are not presented as the reason.
  assert.doesNotMatch(empty, /serve_attempt|サーブ/);
  assert.doesNotMatch(empty, /0%/);
  assert.doesNotMatch(empty, /少数/);
  assert.match(textOf(render(cells, someRows(4))), /結果あり 0本（ミス 0・イン 0）／保留 4本/);
});

test("each kind of miss rate states the shots it counted and held, and few counted results are flagged", () => {
  // 8 counted (2 misses), 1 held under the condition and 2 more that might belong.
  const reference = shotCell({ kind: "reference", value: 0.25, numerator: 2, denominator: 8, unresolved: 3 }, 2, 8, 3);
  const few = render({ miss: reference, errors: errorsOf(reference), speed: reference, height: reference }, someRows(9));
  assert.ok(8 < FEW_SHOTS);
  assert.match(few, /参考/);
  assert.match(textOf(few), /結果あり 8本（ミス 2・イン 6）／保留 1本/);
  assert.match(few, /この条件に入るかわからない打球が 2本/);
  assert.match(few, /少数/);

  // 21 counted (3 misses) and 9 held whose results move the rate between 3/30 and 12/30.
  const interval = shotCell({ kind: "interval", low: 3 / 30, high: 12 / 30, reference: null, denominator: 21, unresolved: 9 }, 3, 21, 0, 9);
  const confirmed = shotCell({ kind: "confirmed", value: 1 / 21, numerator: 1, denominator: 21 }, 1, 21);
  const range = render({ miss: interval, errors: errorsOf(confirmed), speed: interval, height: interval }, someRows(30));
  assert.match(range, /10–40%/);
  assert.match(textOf(range), /結果あり 21本（ミス 3・イン 18）／保留 9本/);
  assert.doesNotMatch(range, /入るかわからない/);
  assert.doesNotMatch(range, /少数/);
  // Every breakdown value carries its own count and kind.
  assert.match(range, /ミスの内訳（結果あり 21本のうち）/);
  assert.equal(range.match(/>1本</g)?.length, SHOT_ERRORS.length);
  assert.equal(range.match(/role="img" aria-label="確定"/g)?.length, SHOT_ERRORS.length);

  const exact = render({ miss: confirmed, errors: errorsOf(confirmed), speed: confirmed, height: confirmed }, someRows(21));
  assert.match(exact, /確定/);
  assert.match(textOf(exact), /結果あり 21本（ミス 1・イン 20）／保留 0本/);
});

test("the shot screens read a range as the results of held shots, not of points", () => {
  assert.match(SHOT_KIND_HELP.interval, /^保留の打球の結果しだいで動く幅です/);
  for (const help of Object.values(SHOT_KIND_HELP)) assert.doesNotMatch(help, /ポイント|勝敗/);
});

test("a mean says what its dots and its value each count", () => {
  const speeds = [100, 110, null, 120, 90];
  const mean = shotCell({ kind: "reference", value: 105, numerator: 3, denominator: 3, unresolved: 2 }, 3, 3, 2);
  assert.equal(measureFootnote(mean, speeds), "点: 測れた4本／平均: 採用3本・保留 2本");
  const none = shotCell({ kind: "unavailable", reason: "contact_not_certain" }, 0, 0, 2);
  assert.equal(measureFootnote(none, [100, 110]), "測れた打球は2本ありますが、平均に使える打球はありません");
  assert.equal(measureFootnote(none, [null, null, null]), "測れた打球がありません（この条件の打球 3本）");
  assert.equal(measureFootnote(none, []), "この条件の打球はありません");
  const confirmed = shotCell({ kind: "confirmed", value: 105, numerator: 2, denominator: 2 }, 2, 2);
  assert.equal(measureFootnote(confirmed, [100, 110]), "点: 測れた2本／平均: 採用2本");
  // A mean cannot adopt more shots than the rows measured, nor hold fewer shots than the rows it left out.
  assert.throws(() => meanPopulation(mean, [100, null]), /adopts 3 shots of 1 measured rows/);
  assert.throws(() => meanPopulation(mean, [...speeds, 95]), /leaves 3 rows out but holds 2 shots/);
  assert.deepEqual(meanPopulation({ ...mean, value: { ...mean.value, unresolved: 5 } as MetricValue }, speeds), { measured: 4, adopted: 3, held: 2, uncertain: 3 });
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
        if (under.some((r) => r.outcome.holdReason === OUTCOME_DEPENDENT_CONFIRMATION)) assert.equal(value.kind, "interval");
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
    "判定: 次の打球が続いた（ミス率では保留）",
  );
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
