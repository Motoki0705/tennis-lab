import assert from "node:assert/strict";
import test from "node:test";

import { comparisonMetrics } from "../src/lib/contract/metric-comparison";
import { POSITION_ZONE_METRIC } from "../src/lib/contract/position-analysis";
import { SERVE_METRIC_UNITS } from "../src/lib/contract/serve-analysis";
import type { MatchDetail, MetricCell, MetricDefinition, MetricValue, SideId } from "../src/lib/contract/types";
import { computePointEndings, demoMatches, isResolved } from "../src/lib/demo/generate";

const matches = demoMatches();

function cell(match: MatchDetail, metricId: string, side: SideId): MetricValue {
  const found = match.metrics.find((m) => m.metricId === metricId && m.side === side && m.condition === null);
  assert.ok(found, `${match.id} ${metricId}/${side} is missing`);
  return found.value;
}

test("demo data is synthetic and deterministic", () => {
  assert.ok(matches.length > 0);
  for (const m of matches) assert.equal(m.isDemo, true);
  assert.deepEqual(demoMatches(), matches);
});

test("estimated and unknown winners do not narrow the points-won interval", () => {
  for (const m of matches) {
    const resolved = m.points.filter(isResolved);
    const unresolved = m.points.length - resolved.length;
    assert.ok(m.points.some((p) => p.winner?.status === "estimated"), `${m.id} needs estimated winners to test this`);
    for (const side of ["A", "B"] as const) {
      const value = cell(m, "points_won_rate", side);
      const won = resolved.filter((p) => p.winner.side === side).length;
      assert.equal(value.kind, "interval");
      if (value.kind !== "interval") continue;
      assert.equal(value.denominator, m.points.length);
      assert.equal(value.unresolved, unresolved);
      assert.equal(value.low, won / m.points.length);
      assert.equal(value.high, (won + unresolved) / m.points.length);
      assert.equal(value.reference, won / resolved.length);
    }
  }
});

test("metric cells cover every definition for both sides with valid values", () => {
  for (const m of matches) {
    // The shot, serve and position analysis cells use their own conditioned screens.
    const unconditioned = m.metricDefinitions.filter((d) =>
      !d.id.startsWith("shot.") && !Object.hasOwn(SERVE_METRIC_UNITS, d.id) && d.id !== POSITION_ZONE_METRIC,
    );
    assert.equal(comparisonMetrics(m).length, unconditioned.length);
    for (const def of unconditioned) {
      for (const side of ["A", "B"] as const) {
        const v = cell(m, def.id, side);
        if (v.kind === "interval") assert.ok(0 <= v.low && v.low <= v.high && v.high <= 1);
        if (v.kind === "reference") assert.ok(v.unresolved >= 0 && v.denominator >= 0);
        if (v.kind === "unavailable") assert.ok(v.reason.length > 0);
      }
    }
  }
});

const comparisonDefinition: MetricDefinition = {
  id: "point.win_rate", scope: "side", label: "得点率", description: "得点の割合", group: "scoring",
  unit: "ratio", higherIsBetter: true, definitionVersion: "fixture.v0",
};
const metricDefinitions: MetricDefinition[] = [
  comparisonDefinition,
  { ...comparisonDefinition, id: "conditional.point_win_rate" },
  { ...comparisonDefinition, id: "rally.contact_count", scope: "match", group: "rally", unit: "shots" },
];

function fixedCell(metricId: string, side: SideId | null, condition: string | null, value: number): MetricCell {
  return { metricId, side, condition, value: { kind: "confirmed", value, numerator: null, denominator: null }, evidence: null };
}

const a = fixedCell("point.win_rate", "A", null, 0.6);
const b = fixedCell("point.win_rate", "B", null, 0.4);
const rally = fixedCell("rally.contact_count", null, '{"subject":["point","p-1"]}', 3);
const metrics = [
  fixedCell("point.win_rate", "A", "after_first_serve", 0.9),
  fixedCell("point.win_rate", "A", "after_second_serve", 0.2),
  fixedCell("conditional.point_win_rate", "B", "deep_landing", 0.7),
  rally,
  a,
  b,
];

test("comparison uses only the unconditioned cells for both sides", () => {
  assert.deepEqual(comparisonMetrics({ metricDefinitions, metrics }), [
    { definition: comparisonDefinition, values: { A: a.value, B: b.value }, usesReviewedWinners: false },
  ]);
});

test("the winner source is shown independently from the estimate kind", () => {
  const exact: MetricCell = { ...a, evidence: {
    snapshotId: "1", subjectType: "team", subjectId: "A", filters: {}, binVersion: null,
    status: "complete", estimateKind: "exact", numerator: 3, denominator: 5,
    candidateCount: 5, unknownCount: 0, unknownByReason: {}, excludedByReason: {}, winnerSource: "projects_json",
  } };
  const reference: MetricCell = { ...b, value: { kind: "reference", value: 0.4, numerator: 2, denominator: 5, unresolved: 1 } };
  const [row] = comparisonMetrics({ metricDefinitions: [comparisonDefinition], metrics: [exact, reference] });
  assert.equal(row.usesReviewedWinners, true);
  assert.equal(row.values.A.kind, "confirmed");
  assert.equal(row.values.B.kind, "reference");
});

test("comparison rejects duplicate hidden cells and a missing unconditioned side", () => {
  assert.throws(() => comparisonMetrics({ metricDefinitions, metrics: [...metrics, rally] }), /Duplicate metric cell/);
  assert.throws(() => comparisonMetrics({ metricDefinitions, metrics: metrics.filter((cell) => cell !== b) }), /needs both comparison sides/);
});

test("point endings count only confirmed points with a known cause", () => {
  for (const m of matches) {
    const counted = m.points.filter((p) => isResolved(p) && p.terminalCause !== "unknown");
    const total = m.pointEndings.causes.reduce((sum, c) => {
      assert.ok(c.lost.A !== null && c.lost.B !== null);
      return sum + c.lost.A + c.lost.B;
    }, 0);
    assert.equal(total, counted.length);
    assert.equal(m.pointEndings.excludedPoints, m.points.length - counted.length);
    assert.deepEqual(computePointEndings(m.points), m.pointEndings);
  }
});

test("estimated points keep their status instead of becoming confirmed", () => {
  const point = matches[0].points.find((p) => p.winner?.status === "estimated");
  assert.ok(point);
  assert.equal(isResolved(point), false);
});
