import assert from "node:assert/strict";
import test from "node:test";

import type { MatchDetail, MetricEvidence, MetricValue, SideId } from "../src/lib/contract/types";
import { computePointEndings, demoMatches, isResolved } from "../src/lib/demo/generate";
import { wholeMatchTeamValues } from "../src/lib/metrics";

const matches = demoMatches();

function cell(match: MatchDetail, metricId: string, side: SideId): MetricValue {
  const found = match.metrics.find((m) => m.metricId === metricId && m.side === side);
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
    for (const def of m.metricDefinitions) {
      for (const side of ["A", "B"] as const) {
        const v = cell(m, def.id, side);
        if (v.kind === "interval") assert.ok(0 <= v.low && v.low <= v.high && v.high <= 1);
        if (v.kind === "reference") assert.ok(v.unresolved >= 0 && v.denominator >= 0);
        if (v.kind === "unavailable") assert.ok(v.reason.length > 0);
      }
    }
  }
});

test("the pair comparison uses unfiltered team values from saved analytics", () => {
  const evidence: MetricEvidence = {
    snapshotId: "1", subjectType: "team", subjectId: "A", filters: { shot_role: "serve" },
    binVersion: null, status: "complete", estimateKind: "exact",
    numerator: 3, denominator: 8, candidateCount: 8, unknownCount: 0,
    unknownByReason: {}, excludedByReason: {},
  };
  const filtered = { kind: "confirmed", value: 0.375, numerator: 3, denominator: 8 } as const;
  const total = { kind: "confirmed", value: 0.5, numerator: 10, denominator: 20 } as const;
  const values = wholeMatchTeamValues([
    { metricId: "errors", side: "A", value: filtered, evidence },
    { metricId: "errors", side: "A", value: total, evidence: { ...evidence, filters: {} } },
    { metricId: "shot_count", side: null, value: total, evidence: { ...evidence, subjectType: "player", filters: {} } },
  ]);
  assert.deepEqual([...values], [["errors", { A: total }]]);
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
