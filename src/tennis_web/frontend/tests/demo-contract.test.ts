import assert from "node:assert/strict";
import test from "node:test";

import { comparisonMetrics } from "../src/lib/contract/metric-comparison";
import { POSITION_ZONE_METRIC } from "../src/lib/contract/position-analysis";
import { SERVE_METRIC_UNITS } from "../src/lib/contract/serve-analysis";
import type { MatchDetail, MetricCell, MetricDefinition, MetricValue, SideId } from "../src/lib/contract/types";
import { computePointEndings, demoMatches, demoPositionPage, demoServeAnalysis, demoShotPage, isResolved } from "../src/lib/demo/generate";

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

test("a reading selects one generation across views and counts only filled inputs", () => {
  const [best, old] = matches;
  const [strict, oldStrict] = demoMatches("strict");
  assert.equal(best.source.estimationMode, "best_estimate");
  assert.equal(strict.source.estimationMode, "strict");
  assert.notEqual(best.source.generation, strict.source.generation);
  assert.equal(old.bestEstimateAvailable, false);
  assert.equal(old.source.estimationMode, "strict");
  const fallback = { estimationMode: "strict", fallbackReason: "best_estimate_unavailable" };
  assert.deepEqual(old.source, { ...oldStrict.source, ...fallback });
  assert.equal(oldStrict.source.fallbackReason, null);
  assert.deepEqual(old.metrics, oldStrict.metrics);
  assert.deepEqual(demoShotPage(old.id)?.source, fallback);
  assert.deepEqual(demoServeAnalysis(old.id)?.source, fallback);
  assert.deepEqual(demoPositionPage(old.id, 0, 1)?.source, fallback);
  for (const match of [strict, best]) {
    const { id, source: { estimationMode, generation } } = match;
    assert.equal(demoShotPage(id, estimationMode)?.generation, generation);
    assert.equal(demoServeAnalysis(id, estimationMode)?.generation, generation);
    assert.equal(demoPositionPage(id, 0, 1, estimationMode)?.generation, generation);
    const rate = match.metrics.find((m) => m.metricId === "points_won_rate" && m.side === "A");
    assert.ok(rate?.evidence?.practical);
    assert.equal(rate.evidence.estimatedInputCount, match === best ? 4 : 0);
    assert.equal(rate.evidence.practical.estimatedCount, match === best ? 14 : 10);
    assert.equal(rate.evidence.practical.value, match === best ? 19 / 46 : 19 / 42);
  }
  assert.ok(strict.metrics.every(({ evidence }) => !evidence || evidence.estimatedInputCount === 0));
});

test("the points-won display uses estimated winners and preserves the strict interval", () => {
  for (const m of matches) {
    const resolved = m.points.filter(isResolved);
    const unresolved = m.points.length - resolved.length;
    assert.ok(m.points.some((p) => p.winner?.status === "estimated"), `${m.id} needs estimated winners to test this`);
    for (const side of ["A", "B"] as const) {
      const metric = m.metrics.find((entry) => entry.metricId === "points_won_rate" && entry.side === side);
      assert.ok(metric?.evidence?.practical);
      const winners = m.points.filter((point) => point.winner !== null);
      const won = resolved.filter((p) => p.winner.side === side).length;
      const numerator = winners.filter((point) => point.winner?.side === side).length;
      assert.deepEqual(metric.value, {
        kind: "reference", value: numerator / winners.length, numerator,
        denominator: winners.length, unresolved: m.points.length - winners.length,
      });
      assert.deepEqual(metric.evidence.strictValue, {
        kind: "interval", low: won / m.points.length, high: (won + unresolved) / m.points.length,
        denominator: resolved.length, unresolved, reference: null,
      });
      assert.equal(metric.evidence.practical.bySource.inferred_winner, winners.length - resolved.length);
    }
  }
});

test("metric cells cover every definition for both sides with valid values", () => {
  for (const m of matches) {
    // The shot, serve and position analysis cells use their own conditioned screens.
    const unconditioned = m.metricDefinitions.filter((d) =>
      d.scope === "side" && !d.id.startsWith("shot.") && !Object.hasOwn(SERVE_METRIC_UNITS, d.id) && d.id !== POSITION_ZONE_METRIC,
    );
    assert.equal(comparisonMetrics(m).length, unconditioned.length);
    for (const def of unconditioned) {
      for (const side of ["A", "B"] as const) {
        const v = cell(m, def.id, side);
        if (v.kind !== "unavailable" && def.unit === "ratio") assert.ok(0 <= v.value && v.value <= 1);
        if (v.kind === "reference") assert.ok(v.unresolved >= 0 && v.denominator >= 0);
        if (v.kind === "unavailable") assert.ok(v.reason.length > 0);
      }
    }
  }
});

test("the demo holds shared service games and counts break points by their server", () => {
  for (const match of matches) for (const { id: side, players } of match.sides) {
    const regular = match.games.filter(({ isFinalGame }) => !isFinalGame);
    const receiving = side === "A" ? "B" : "A";
    for (const { id } of players) {
      const game = match.metrics.find(({ metricId, playerId }) => metricId === "game.service_win_rate" && playerId === id);
      assert.ok(game?.evidence?.practical);
      assert.equal(game.value.kind, "unavailable");
      assert.equal(game.evidence.unknownByReason.game_server_player_unresolved, regular.filter(({ server }) => server === side).length);
      const saved = match.metrics.find(({ metricId, playerId }) => metricId === "score.break_point_saved_rate" && playerId === id);
      assert.ok(saved?.evidence?.practical);
      const chances = match.points.filter(({ gameIndex, server, scoreBefore, winner }) =>
        regular.some(({ index }) => index === gameIndex) && server?.playerId === id && winner !== null && scoreBefore !== null
        && scoreBefore.points[receiving] >= 3 && scoreBefore.points[receiving] > scoreBefore.points[side]);
      assert.equal(saved.evidence.practical.denominator, chances.length);
      assert.equal(saved.evidence.practical.numerator, chances.filter(({ winner }) => winner?.side === side).length);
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
  return { metricId, side, playerId: null, condition, value: { kind: "confirmed", value, numerator: null, denominator: null }, evidence: null };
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
  const playerMetric = { ...a, side: null, playerId: "a1" };
  assert.deepEqual(comparisonMetrics({
    metricDefinitions: [...metricDefinitions, { ...comparisonDefinition, scope: "player" }],
    metrics: [...metrics, playerMetric],
  }), [
    { definition: comparisonDefinition, cells: { A: a, B: b } },
  ]);
});

test("the winner source is shown independently from the estimate kind", () => {
  const exact: MetricCell = { ...a, evidence: {
    snapshotId: "1", subjectType: "team", subjectId: "A", filters: {}, binVersion: null,
    status: "complete", estimateKind: "exact", numerator: 3, denominator: 5,
    candidateCount: 5, unknownCount: 0, unknownByReason: {}, excludedByReason: {}, winnerSource: "projects_json",
    estimatedInputCount: 0, strictValue: a.value, practical: null,
  } };
  const reference: MetricCell = { ...b, value: { kind: "reference", value: 0.4, numerator: 2, denominator: 5, unresolved: 1 } };
  const [row] = comparisonMetrics({ metricDefinitions: [comparisonDefinition], metrics: [exact, reference] });
  assert.equal(row.cells.A.evidence?.winnerSource, "projects_json");
  assert.equal(row.cells.A.value.kind, "confirmed");
  assert.equal(row.cells.B.value.kind, "reference");
});

test("comparison rejects duplicate hidden cells and a missing unconditioned side", () => {
  assert.throws(() => comparisonMetrics({ metricDefinitions, metrics: [...metrics, rally] }), /Duplicate metric cell/);
  assert.throws(() => comparisonMetrics({ metricDefinitions, metrics: metrics.filter((cell) => cell !== b) }), /needs both comparison sides/);
});

test("point endings count inferred winners and preserve confirmed losses", () => {
  for (const m of matches) {
    const practical = m.points.filter((p) => p.winner && p.terminalCause !== "unknown");
    const confirmed = practical.filter(isResolved);
    assert.equal(m.pointEndings.excludedPoints, m.points.length - confirmed.length);
    for (const row of m.pointEndings.causes) {
      for (const side of ["A", "B"] as const) {
        const selected = practical.filter((p) => p.winner?.side !== side);
        const inferred = selected.filter((p) => p.winner?.status === "estimated").length;
        assert.equal(row.lost[side], selected.filter((p) => p.terminalCause === row.cause).length);
        assert.equal(row.confirmedLost[side], confirmed.filter((p) => p.winner.side !== side && p.terminalCause === row.cause).length);
        assert.equal(row.practical[side].bySource.inferred_winner ?? 0, inferred);
      }
    }
    assert.ok(practical.length > confirmed.length);
    const baseline = demoMatches("strict").find((match) => match.id === m.id)!;
    const filled = m.points.filter((point, i) => point.winner && !baseline.points[i].winner);
    const expected = m.id === "demo-001" ? 4 : 0;
    assert.deepEqual(filled.map((point) => point.winner?.side), Array(expected).fill("B"));
    for (const row of m.pointEndings.causes) {
      assert.deepEqual(row.estimatedInputCount, { A: expected, B: expected });
    }
    for (const row of baseline.pointEndings.causes) {
      assert.deepEqual(row.estimatedInputCount, { A: 0, B: 0 });
    }
  }
});

test("a lone estimated loss fills the chart and leaves confirmed counts unavailable", () => {
  const point = matches[0].points.find((p) => p.winner?.status === "estimated" && p.terminalCause !== "unknown");
  assert.ok(point?.winner);
  const endings = computePointEndings([point]);
  const row = endings.causes.find((entry) => entry.cause === point.terminalCause);
  assert.ok(row);
  const loser = point.winner.side === "A" ? "B" : "A";
  assert.deepEqual(row.confirmedLost, { A: null, B: null });
  assert.deepEqual(row.practical[loser].bySource, { inferred_winner: 1 });
  assert.equal(row.lost[loser], 1);
  assert.equal(row.lost[point.winner.side], null);
});

test("estimated points keep their status instead of becoming confirmed", () => {
  const point = matches[0].points.find((p) => p.winner?.status === "estimated");
  assert.ok(point);
  assert.equal(isResolved(point), false);
});
