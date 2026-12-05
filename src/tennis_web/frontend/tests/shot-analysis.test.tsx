import assert from "node:assert/strict";
import test from "node:test";
import { renderToStaticMarkup } from "react-dom/server";

import { MissSummary, FEW_SHOTS } from "../src/components/shots/miss-summary";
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
  isAnalysisStroke,
  SHOT_ERRORS,
  shotConditionKey,
  shotConditions,
  shotMetricTable,
  shotOutcomeGroup,
  ZONE_RANGE,
  type ShotCellSet,
} from "../src/lib/contract/shot-analysis";
import type { MatchDetail, MetricCell, MetricValue, ShotAnalysisOutcome, ShotAnalysisRow, ShotPage } from "../src/lib/contract/types";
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
  // A mean's denominator is the measured shots of its condition.
  const holds = (v: MetricValue, rows: ShotAnalysisRow[]) => {
    const measured = rows.filter((r) => r.speedKmh !== null).length;
    return v.kind === "unavailable" ? measured === 0 : v.denominator === measured;
  };
  for (const side of ["A", "B"] as const) {
    for (const stroke of ANALYSIS_STROKES) {
      const rows = rowsUnder(page.shots, side, { stroke });
      assert.ok(rows.every((r) => r.stroke === stroke));
      assert.ok(holds(table[side][`stroke=${stroke}`].speed, rows), `${side} ${stroke}`);
    }
    for (const zone of CONTACT_ZONES) assert.ok(holds(table[side][`zone=${zone}`].speed, rowsUnder(page.shots, side, { zone })), `${side} ${zone}`);
  }
  // The zone cells hold shots the stroke cells cannot: unknown strokes and centre volleys.
  assert.ok(page.shots.some((s) => s.zone !== null && s.hitter.side !== null && (s.stroke === null || s.stroke === "volley_center")));
});

test("the demo shot cells exercise all four value kinds", () => {
  const kinds = new Set(match.metrics.filter((c) => c.metricId.startsWith("shot.")).map((c) => c.value.kind));
  assert.deepEqual([...kinds].sort(), ["confirmed", "interval", "reference", "unavailable"]);
});

function render(cells: ShotCellSet, shots = 30) {
  return renderToStaticMarkup(
    <TooltipProvider>
      <MissSummary cells={cells} shots={shots} color="blue" />
    </TooltipProvider>,
  );
}

const unavailable: MetricValue = { kind: "unavailable", reason: "excluded_in_v4, other_bin, serve_attempt" };

test("an unavailable miss rate says by counts why it is missing, with a dash, never zero", () => {
  const cells: ShotCellSet = {
    miss: unavailable,
    errors: Object.fromEntries(SHOT_ERRORS.map((e) => [e, unavailable])) as ShotCellSet["errors"],
    speed: unavailable,
    height: unavailable,
  };
  const none = render(cells, 0);
  assert.match(none, /出せません/);
  assert.match(none, /この条件の打球はありません/);
  // The API's codes also name every population left out, so they are not presented as the reason.
  assert.doesNotMatch(none, /serve_attempt|サーブ/);
  assert.doesNotMatch(none, /0%/);
  assert.doesNotMatch(none, /少数/);
  assert.match(render(cells, 4), /結果を数えられる打球がありません（この条件の打球 4本）/);
});

test("each kind of miss rate states its population, and few known results are flagged", () => {
  const reference: MetricValue = { kind: "reference", value: 0.25, numerator: 2, denominator: 8, unresolved: 3 };
  const interval: MetricValue = { kind: "interval", low: 0.1, high: 0.4, reference: 0.2, denominator: 21, unresolved: 9 };
  const confirmed: MetricValue = { kind: "confirmed", value: 0.1, numerator: 3, denominator: 30 };
  const errors = (v: MetricValue) => Object.fromEntries(SHOT_ERRORS.map((e) => [e, v])) as ShotCellSet["errors"];

  const few = render({ miss: reference, errors: errors(reference), speed: unavailable, height: unavailable });
  assert.ok(8 < FEW_SHOTS);
  assert.match(few, /参考/);
  assert.match(few, /結果を数えた8本中 2本・保留 3本/);
  assert.match(few, /少数/);

  const range = render({ miss: interval, errors: errors(confirmed), speed: unavailable, height: unavailable });
  assert.match(range, /10–40%/);
  assert.match(range, /結果を数えた21本・保留 9本・数えた分だけなら 20%/);
  // A breakdown of another kind than the headline says which kind it is.
  assert.match(range, /（確定）/);
  assert.doesNotMatch(range, /少数/);

  const exact = render({ miss: confirmed, errors: errors(confirmed), speed: unavailable, height: unavailable });
  assert.match(exact, /確定/);
  assert.match(exact, /30本中 3本/);
});

test("the result filter groups shots as the miss rate counts them", () => {
  const rows = page.shots;
  const groups = ["miss", "legal", "unresolved"] as const;
  assert.equal(groups.reduce((n, g) => n + filterByResult(rows, g).length, 0), rows.length);
  // A result that only one outcome could have confirmed is shown but counted as unresolved.
  const held = rows.filter((r) => r.outcome.holdReason === OUTCOME_DEPENDENT_CONFIRMATION);
  assert.ok(held.length > 0 && held.every((r) => r.outcome.result !== null));
  assert.ok(held.every((r) => filterByResult([r], "unresolved").length === 1));

  // The filter counts are the rate's population, cell by cell.
  const table = shotMetricTable(match);
  assert.ok(table);
  for (const side of ["A", "B"] as const) {
    for (const condition of shotConditions()) {
      const selected = rows.filter(
        (r) => r.hitter.side === side && (!condition.stroke || r.stroke === condition.stroke) && (!condition.zone || r.zone === condition.zone),
      );
      const miss: MetricValue = table[side][shotConditionKey(condition)].miss;
      const known = selected.length - filterByResult(selected, "unresolved").length;
      if (miss.kind === "unavailable") assert.equal(known, 0);
      else {
        assert.equal(miss.denominator, known);
        if (miss.kind !== "interval") assert.equal(miss.numerator, filterByResult(selected, "miss").length);
        // Held shots include those that might belong to the condition, so there are at least as many as the rows show.
        if (miss.kind !== "confirmed") assert.ok(miss.unresolved >= selected.length - known);
      }
    }
  }
  assert.doesNotThrow(() => checkRowsAgainstCells(table, rows));
});

test("rows that disagree with the rates stop the screen instead of contradicting it", () => {
  const table = shotMetricTable(match);
  assert.ok(table);
  // A range carries no numerator, so the flip is checked under a cell that has one.
  const counted = page.shots.findIndex(
    (r) =>
      r.hitter.side !== null &&
      isAnalysisStroke(r.stroke) &&
      shotOutcomeGroup(r.outcome) === "legal" &&
      ["confirmed", "reference"].includes(table[r.hitter.side][shotConditionKey({ stroke: r.stroke })].miss.kind),
  );
  assert.ok(counted >= 0);
  const flipped = page.shots.map((r, i) => (i === counted ? { ...r, outcome: { ...r.outcome, result: "net_error" as const } } : r));
  assert.throws(() => checkRowsAgainstCells(table, flipped), /Shot rows disagree with the (miss|net_error) rate/);
  const dropped = page.shots.filter((_, i) => i !== counted);
  assert.throws(() => checkRowsAgainstCells(table, dropped), /Shot rows disagree/);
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
    const miss: MetricValue = table[side]["stroke=forehand"].miss;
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
