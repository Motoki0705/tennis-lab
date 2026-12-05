import assert from "node:assert/strict";
import test from "node:test";
import { renderToStaticMarkup } from "react-dom/server";

import { MissSummary, FEW_SHOTS } from "../src/components/shots/miss-summary";
import { shotPointHref } from "../src/components/shots/shot-list";
import { filterByResult } from "../src/components/shots/shot-screen";
import { TooltipProvider } from "../src/components/ui/tooltip";
import {
  ANALYSIS_STROKES,
  CONTACT_ZONES,
  joinShotPages,
  SHOT_ERRORS,
  shotConditionKey,
  shotConditions,
  shotMetricTable,
  ZONE_RANGE,
  type ShotCellSet,
} from "../src/lib/contract/shot-analysis";
import type { MatchDetail, MetricCell, MetricValue, ShotAnalysisRow, ShotPage } from "../src/lib/contract/types";
import { demoMatches, demoShotPage } from "../src/lib/demo/generate";
import { shotResultGroup } from "../src/lib/format";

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
  // Speed cells count every shot of their condition: measured ones plus the unmeasured remainder.
  const holds = (v: MetricValue, shots: number) => {
    if (v.kind === "unavailable") return shots === 0 ? v.reason === "この条件の打球がありません。" : v.reason === "測れた打球がありません。";
    if (v.kind === "confirmed") return v.denominator === shots;
    if (v.kind === "reference") return v.denominator + v.unresolved === shots;
    return false;
  };
  for (const side of ["A", "B"] as const) {
    const rows = page.shots.filter((s) => s.hitter.side === side);
    for (const stroke of ANALYSIS_STROKES) {
      assert.ok(holds(table[side][`stroke=${stroke}`].speed, rows.filter((s) => s.stroke === stroke).length), `${side} ${stroke}`);
    }
    for (const zone of CONTACT_ZONES) {
      assert.ok(holds(table[side][`zone=${zone}`].speed, rows.filter((s) => s.zone === zone).length), `${side} ${zone}`);
    }
    // The zone cells together hold more shots than the stroke cells of those zones: unknown strokes and centre volleys.
    const zoned = rows.filter((s) => s.zone !== null);
    assert.ok(zoned.some((s) => s.stroke === null || s.stroke === "volley_center"));
  }
});

test("the demo shot cells exercise all four value kinds", () => {
  const kinds = new Set(match.metrics.filter((c) => c.metricId.startsWith("shot.")).map((c) => c.value.kind));
  assert.deepEqual([...kinds].sort(), ["confirmed", "interval", "reference", "unavailable"]);
});

function render(cells: ShotCellSet) {
  return renderToStaticMarkup(
    <TooltipProvider>
      <MissSummary cells={cells} color="blue" />
    </TooltipProvider>,
  );
}

const unavailable: MetricValue = { kind: "unavailable", reason: "結果がわかった打球がありません。" };

test("an unavailable miss rate shows its reason and a dash, never zero", () => {
  const html = render({
    miss: unavailable,
    errors: Object.fromEntries(SHOT_ERRORS.map((e) => [e, unavailable])) as ShotCellSet["errors"],
    speed: unavailable,
    height: unavailable,
  });
  assert.match(html, /出せません/);
  assert.match(html, /結果がわかった打球がありません。/);
  assert.doesNotMatch(html, /0%/);
  assert.doesNotMatch(html, /少数/);
});

test("each kind of miss rate states its population, and few known results are flagged", () => {
  const reference: MetricValue = { kind: "reference", value: 0.25, numerator: 2, denominator: 8, unresolved: 3 };
  const interval: MetricValue = { kind: "interval", low: 0.1, high: 0.4, reference: 0.2, denominator: 30, unresolved: 9 };
  const confirmed: MetricValue = { kind: "confirmed", value: 0.1, numerator: 3, denominator: 30 };
  const errors = (v: MetricValue) => Object.fromEntries(SHOT_ERRORS.map((e) => [e, v])) as ShotCellSet["errors"];

  const few = render({ miss: reference, errors: errors(reference), speed: unavailable, height: unavailable });
  assert.ok(8 < FEW_SHOTS);
  assert.match(few, /参考/);
  assert.match(few, /結果がわかった8本中 2本・結果不明 3本/);
  assert.match(few, /少数/);

  const range = render({ miss: interval, errors: errors(confirmed), speed: unavailable, height: unavailable });
  assert.match(range, /10–40%/);
  assert.match(range, /30本中 結果不明 9本・わかった分だけなら 20%/);
  // A breakdown of another kind than the headline says which kind it is.
  assert.match(range, /（確定）/);
  assert.doesNotMatch(range, /少数/);

  const exact = render({ miss: confirmed, errors: errors(confirmed), speed: unavailable, height: unavailable });
  assert.match(exact, /確定/);
  assert.match(exact, /30本中 3本/);
});

test("the result filter never counts an unknown call as in or as a miss", () => {
  const rows = page.shots;
  const groups = ["miss", "in", "unknown"] as const;
  assert.equal(groups.reduce((n, g) => n + filterByResult(rows, g).length, 0), rows.length);
  for (const row of filterByResult(rows, "in")) assert.equal(row.landing?.call, "in");
  for (const row of filterByResult(rows, "unknown")) assert.ok(!row.netFault && row.landing?.call !== "in" && row.landing?.call !== "out");
  assert.equal(shotResultGroup({ netFault: false, landing: { x: 0, y: 3, source: "estimated", call: "unknown" } }), "unknown");
});

test("a shot links to its point with the shot selected, and an unlinked shot has no link", () => {
  assert.equal(shotPointHref("m-1", { id: "s-9", pointId: "p 3" }), "/matches/m-1/points?point=p+3&shot=s-9");
  assert.equal(shotPointHref("m-1", { id: "s-9", pointId: null }), null);
});

test("the demo match keeps the shot analysis out of the side comparison", () => {
  const detail: MatchDetail = match;
  assert.ok(detail.metrics.filter((c) => c.metricId.startsWith("shot.")).every((c) => c.condition !== null));
});
