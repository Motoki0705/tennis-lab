import assert from "node:assert/strict";
import test from "node:test";

import openapi from "../../backend/openapi.json";
import { playerSubject } from "../src/lib/contract/metric-subject";
import { loadPositionPages, positionZonePopulation, positionZoneTable, type PositionZoneSubject } from "../src/lib/contract/position-analysis";
import {
  POSITION_OUTCOMES, POSITION_PHASES, POSITION_ZONES,
  type MetricCell, type MetricDefinition, type PlayerPosition, type PositionPage,
} from "../src/lib/contract/types";
import { demoMatches, demoPositionPage } from "../src/lib/demo/generate";
import { positionViewData } from "../src/lib/viz3d/adapters";

const GEN = "api-generation";
const API_ROW: PlayerPosition = {
  id: "1", phase: "serve_contact", pointId: "p-5", shotId: "s-23", clipId: "clip_008",
  frame: 30, timeSec: 1, slot: 0, localTrackId: 5, playerId: "a1", displayName: "選手甲", side: "A", winnerSide: "B", outcome: "lost",
  position: { x: -1, y: -2 }, zone: "net_to_service_line",
  missingReason: null, outcomeMissingReason: null, zoneMissingReason: null,
  quality: { observed: true, positionValid: true, rejectionCode: 0, frameUncertainty: 1, timingSpreadM: 0.1, timingSpreadMissingReason: null },
  input: {
    manifestSha256: "1".repeat(64), sceneSchemaVersion: 5, sceneSha256: "2".repeat(64), sceneIndexSha256: "3".repeat(64),
    positionVersion: "player_position.v1", zoneVersion: "player_position_zone.v1",
  },
  inputSha256: "4".repeat(64),
  evidence: {
    identity: null, pair: null, pairKey: "team_a", teamAssignmentIds: [], sourceCourtEndOfA: -1,
    sourceEventId: "contact", eventStatus: "confirmed", winnerSource: "projects_json", projectsSha256: "5".repeat(64),
    outcomeLabelId: "9", sequencePointId: "6",
  },
};

const PAGED_ROWS = Array.from({ length: 501 }, (_, i) => ({ ...API_ROW, id: String(i + 1) }));
const PAGE: PositionPage = {
  source: { estimationMode: "strict", fallbackReason: null },
  generation: GEN, coordinateSystem: "court_pair_a_negative_y", unavailableReason: null,
  positions: PAGED_ROWS.slice(0, 500), total: 501, offset: 0, limit: 500,
  coverage: { rows: 501, withPosition: 501, withOutcome: 501, missingByReason: {}, unassignedByReason: {}, outcomeMissingByReason: {}, zoneMissingByReason: {} },
};
const NEXT_PAGE = { ...PAGE, positions: PAGED_ROWS.slice(500), offset: 500 };

test("positions use the unfiltered API limit, versioned coordinates and phase enum", () => {
  const { parameters } = openapi.paths["/v0/matches/{id}/positions"].get;
  assert.equal(parameters.find((p) => p.name === "limit")?.schema.maximum, 500);
  const schemas = openapi.components.schemas;
  assert.deepEqual(POSITION_PHASES, schemas.PlayerPosition.properties.phase.enum);
  assert.deepEqual(Object.keys(API_ROW).sort(), [...schemas.PlayerPosition.required].sort());
  assert.deepEqual(Object.keys(PAGE).sort(), Object.keys(schemas.PositionPage.properties).sort());
  assert.equal(PAGE.coordinateSystem, schemas.PositionPage.properties.coordinateSystem.const);
});

test("positions join a full and a partial API page in request order", async () => {
  const requests: number[][] = [];
  const result = await loadPositionPages(GEN, async (offset, limit) => {
    requests.push([offset, limit]);
    return offset === 0 ? PAGE : NEXT_PAGE;
  });
  assert.deepEqual(requests, [[0, 500], [500, 500]]);
  assert.deepEqual(result.positions.map((row) => row.id), PAGED_ROWS.map((row) => row.id));
  assert.equal(result.generation, GEN);
  assert.equal(result.coverage.rows, 501);
});

test("remaining position pages start together and are joined by offset", async () => {
  const rows = Array.from({ length: 1001 }, (_, i) => ({ ...API_ROW, id: String(i + 1) }));
  const first: PositionPage = {
    ...PAGE,
    total: rows.length,
    coverage: { ...PAGE.coverage, rows: rows.length, withPosition: rows.length, withOutcome: rows.length },
  };
  const requests: number[] = [];
  let sendMiddle!: (page: PositionPage) => void;
  const middle = new Promise<PositionPage>((resolve) => { sendMiddle = resolve; });
  const loaded = loadPositionPages(undefined, (offset) => {
    requests.push(offset);
    if (offset === 0) return first;
    if (offset === 500) return middle;
    return { ...first, offset, positions: rows.slice(offset) };
  });
  await Promise.resolve();
  assert.deepEqual(requests, [0, 500, 1000]);
  sendMiddle({ ...first, offset: 500, positions: rows.slice(500, 1000) });
  assert.deepEqual((await loaded).positions.map((row) => row.id), rows.map((row) => row.id));
});

test("positions reject stale generations even for an empty page", async () => {
  const empty: PositionPage = {
    ...PAGE, total: 0, positions: [], unavailableReason: "positioning_requires_extraction",
    coverage: { ...PAGE.coverage, rows: 0, withPosition: 0, withOutcome: 0 },
  };
  const unavailable = await loadPositionPages(GEN, () => empty);
  assert.equal(unavailable.unavailableReason, "positioning_requires_extraction");
  assert.equal(positionZoneTable({ metricDefinitions: [], metrics: [], players: [] }, unavailable), null);
  await assert.rejects(loadPositionPages("other-generation", () => empty), {
    name: "PositionGenerationMismatch", message: /offset 0 differs from match generation/,
  });
  await assert.rejects(loadPositionPages(null, () => empty), /offset 0 differs from match generation/);
  await assert.rejects(loadPositionPages(GEN, (offset) => offset === 0 ? PAGE : { ...NEXT_PAGE, generation: "new" }), {
    name: "PositionGenerationMismatch", message: /offset 500 differs from match generation/,
  });
});

test("positions reject skipped, repeated or inconsistent page contents", async () => {
  const read = (page: PositionPage) => loadPositionPages(GEN, (offset) => offset === 0 ? PAGE : page);
  for (const change of [{ offset: 499 }, { total: 500 }, { limit: 100 }, { positions: [] }]) {
    await assert.rejects(read({ ...NEXT_PAGE, ...change }), /Invalid position pagination/);
  }
  await assert.rejects(read({ ...NEXT_PAGE, coverage: { ...PAGE.coverage, withPosition: 500 } }), /Inconsistent position coverage/);
  await assert.rejects(read({ ...NEXT_PAGE, positions: [PAGED_ROWS[0]] }), /Duplicate position id 1/);
  await assert.rejects(read({ ...NEXT_PAGE, positions: [{ ...PAGED_ROWS[500], position: null }] }), /missing reason/);
  await assert.rejects(read({ ...NEXT_PAGE, positions: [{ ...PAGED_ROWS[500], outcome: "won" }] }), /Invalid outcome/);
  await assert.rejects(read({ ...NEXT_PAGE, positions: [{ ...PAGED_ROWS[500], position: { x: Infinity, y: 2 } }] }), /Invalid coordinates/);
});

const END_HOLD = "point_end_unresolved";
const ROWS: PlayerPosition[] = [
  API_ROW,
  { ...API_ROW, id: "2", slot: 1, playerId: "a2", position: { x: 2, y: -6.38 }, zone: null, zoneMissingReason: "timing_window_crosses_zone" },
  { ...API_ROW, id: "3", slot: 2, playerId: "b1", side: "B", outcome: "won", position: { x: 4, y: 9 }, zone: "service_line_to_baseline" },
  { ...API_ROW, id: "4", slot: 3, playerId: "b2", side: "B", outcome: "won", position: { x: -3, y: 13 }, zone: "behind_baseline" },
  ...Array.from({ length: 4 }, (_, slot): PlayerPosition => ({
    ...API_ROW, id: String(slot + 5), slot, phase: "point_end", shotId: null, frame: null, timeSec: null, playerId: null,
    side: null, outcome: null, position: null, zone: null, missingReason: END_HOLD, outcomeMissingReason: END_HOLD, zoneMissingReason: END_HOLD,
  })),
];
const SMALL_PAGE: PositionPage = {
  ...PAGE, positions: ROWS, total: 8,
  coverage: {
    rows: 8, withPosition: 4, withOutcome: 4,
    missingByReason: { [END_HOLD]: 4 }, unassignedByReason: { [END_HOLD]: 4 },
    outcomeMissingByReason: { [END_HOLD]: 4 }, zoneMissingByReason: { [END_HOLD]: 4, timing_window_crosses_zone: 1 },
  },
};

test("an unassigned slot can hold only the outcome of a pair with space remaining", () => {
  const moment = ROWS.slice(0, 4).map((row) => row.playerId === "a2" ? {
    ...row, playerId: null, displayName: null, side: null, outcome: null, outcomeMissingReason: "pair_assignment_unresolved",
  } : row);
  const player = playerSubject("a2");
  assert.deepEqual(positionZonePopulation(moment, "serve_contact", player, "lost"), {
    candidateCount: 1, zones: [], unknownByReason: { position_player_unresolved: 1 },
  });
  assert.deepEqual(positionZonePopulation(moment, "serve_contact", player, "won"), {
    candidateCount: 0, zones: [], unknownByReason: {},
  });
});

const DEFINITION: MetricDefinition = {
  id: "position.zone_share", definitionVersion: "2", label: "Fixture", description: "Fixture", group: "rally",
  scope: "side", unit: "ratio", higherIsBetter: null,
};

function snapshotFixture() {
  // B won one point. At the serve A has one known zone and one uncertain zone,
  // B has two known zones, and the end has two unassigned slots for each side.
  const metrics: MetricCell[] = [];
  for (const phase of POSITION_PHASES) for (const side of ["A", "B"] as const) for (const outcome of POSITION_OUTCOMES) {
    const belongs = (side === "B" ? outcome === "won" : outcome === "lost") && phase !== "shot_contact";
    const zones = belongs && phase === "serve_contact"
      ? side === "A" ? ["net_to_service_line"] : ["service_line_to_baseline", "behind_baseline"]
      : [];
    const d = zones.length;
    const missing = (belongs ? 2 : 0) - d;
    const reason = phase === "point_end" ? "player_side_unresolved" : "timing_window_crosses_zone";
    for (const zone of POSITION_ZONES) {
      const n = Number(zones.includes(zone));
      const condition = `phase=${phase}&outcome=${outcome}&zone=${zone}`;
      const candidateCount = belongs ? 2 : 0;
      const value: MetricCell["value"] = d > 0
        ? { kind: "reference", value: n / d, numerator: n, denominator: d, unresolved: missing }
        : { kind: "unavailable", reason: missing ? reason : "no_resolved_observations" };
      metrics.push({
        metricId: "position.zone_share", side, playerId: null, condition, value,
        evidence: {
          snapshotId: String(metrics.length), subjectType: "team", subjectId: side,
          filters: { phase, outcome, zone }, binVersion: "player_position_zone.v1",
          status: d === 0 ? "unavailable" : missing ? "partial" : "complete", estimateKind: d === 0 ? "unavailable" : "reference",
          numerator: n, denominator: d, candidateCount, unknownCount: missing,
          unknownByReason: missing ? { [reason]: missing } : {}, excludedByReason: {}, winnerSource: "projects_json", estimatedInputCount: 0,
          strictValue: { ...value },
          practical: {
            version: "practical.v1", value: value.kind === "unavailable" ? null : value.value,
            numerator: n, denominator: d, candidateCount, unknownCount: missing,
            estimatedCount: 0, bySource: {}, measurementSum: null,
          },
        },
      });
    }
  }
  return { metricDefinitions: [DEFINITION], metrics, players: [] };
}

test("paired slot counts, saved zone rates and reasons remain distinct from drawable positions", async () => {
  const analysis = await loadPositionPages(GEN, () => SMALL_PAGE);
  const table = positionZoneTable(snapshotFixture(), analysis);
  assert.ok(table);
  const [a, b] = table.serve_contact;
  assert.equal(a.lost.denominator, 1);
  assert.deepEqual(a.lost.shares.net_to_service_line.value, { kind: "reference", value: 1, numerator: 1, denominator: 1, unresolved: 1 });
  assert.deepEqual(a.lost.unknownByReason, { timing_window_crosses_zone: 1 });
  assert.deepEqual(b.won.shares.behind_baseline.value, { kind: "reference", value: 0.5, numerator: 1, denominator: 2, unresolved: 0 });
  assert.equal(table.point_end[0].lost.shares.net_to_service_line.value.kind, "unavailable");
  assert.deepEqual(table.point_end[0].lost.unknownByReason, { player_side_unresolved: 2 });
  assert.equal(table.point_end[0].won.candidateCount, 0);
  assert.equal(analysis.coverage.unassignedByReason[END_HOLD], 4);
});

test("best-estimate zone slots affect only the rate, including individual membership and omitted contacts", () => {
  const rows: PlayerPosition[] = ROWS.slice(0, 4).map((row) => row.playerId === "a2" ? {
    ...row, position: null, missingReason: "player_not_observed", playerId: null, side: null, outcome: null,
    outcomeMissingReason: "pair_assignment_unresolved", zoneMissingReason: "player_not_observed",
    zonePopulation: {
      side: "A", playerId: "a2", outcome: "lost", outcomeMissingReason: null,
      zone: "behind_baseline", zoneMissingReason: null,
    },
  } : row);
  const inactive = rows.map((row) => ({ ...row, shotId: "s-25", zonePopulation: "outside_play" as const }));
  const all = [...rows, ...inactive];
  assert.deepEqual(positionZonePopulation(all, "serve_contact", "A", "lost"), {
    candidateCount: 2, zones: ["net_to_service_line", "behind_baseline"], unknownByReason: {},
  });
  assert.deepEqual(positionZonePopulation(all, "serve_contact", playerSubject("a2"), "lost"), {
    candidateCount: 1, zones: ["behind_baseline"], unknownByReason: {},
  });
  assert.equal(rows[1].zone, null);
  assert.equal(rows[1].position, null);
});

test("coverage and zone cells that disagree with complete position rows are errors", async () => {
  const analysis = await loadPositionPages(GEN, () => SMALL_PAGE);
  await assert.rejects(loadPositionPages(GEN, () => ({
    ...SMALL_PAGE, coverage: { ...SMALL_PAGE.coverage, unassignedByReason: { [END_HOLD]: 8 } },
  })), /coverage does not match/);
  const match = snapshotFixture();
  assert.throws(() => positionZoneTable({ ...match, metrics: match.metrics.slice(1) }, analysis), /inconsistent position zone definition or cells/);
  const rate = match.metrics.find((cell) => cell.side === "A" && cell.condition === "phase=serve_contact&outcome=lost&zone=net_to_service_line");
  assert.ok(rate?.evidence && rate.value.kind === "reference");
  rate.value.value = 0.5;
  assert.throws(() => positionZoneTable(match, analysis), /zone cell A\/phase=serve_contact&outcome=lost/);
});

test("position adapter keeps API coordinates, quality, result and exact evidence point", () => {
  const demo = demoMatches()[0];
  const original = demo.points[0];
  const point = { ...original, id: "p-5", index: 7, media: { ...original.media, videoAvailable: true }, shots: [{ ...original.shots[0], id: "s-23", index: 2 }] };
  const match = { points: [point], players: [{ ...demo.players[0], id: "a1", displayName: "選手甲" }] };
  const data = positionViewData([API_ROW, {
    ...ROWS[2], winnerSide: null, outcome: null, outcomeMissingReason: "confirmed_winner_unavailable", quality: { ...API_ROW.quality, observed: null },
  }, ROWS[4]], match);
  assert.deepEqual(data.samples[0], {
    id: "1", side: "A", playerId: "a1", x: -1, y: -2, quality: "observed", group: "lost",
    label: "第7ポイント 第2打 選手甲", point: { pointId: "p-5", hasVideo: true },
  });
  assert.equal(data.samples[1].group, "unresolved");
  assert.equal(data.samples[1].quality, "unknown");
  assert.deepEqual(data.missing, [{ reason: "ポイントの終了時刻が不明", count: 1 }]);
  assert.ok(data.outcomeMissing.some(({ reason }) => reason === "ポイントの勝敗が未確定"));
  assert.throws(() => positionViewData([API_ROW], { ...match, points: [] }), /outside the match/);
});

test("demo match detail and position pages agree across the 500-row boundary", async () => {
  for (const match of demoMatches()) {
    const analysis = await loadPositionPages(match.source.generation, (offset, limit) => {
      const page = demoPositionPage(match.id, offset, limit);
      assert.ok(page);
      return page;
    });
    assert.ok(analysis.positions.length > 500);
    assert.equal(analysis.positions.length, 4 * match.points.reduce((n, p) => n + p.shots.length + 1, 0));
    assert.ok(analysis.coverage.missingByReason.player_not_observed > 0);
    assert.ok(analysis.coverage.outcomeMissingByReason.confirmed_winner_unavailable > 0);
    const table = positionZoneTable(match, analysis);
    assert.equal(table?.shot_contact.length, 2 + match.players.length);
    for (const player of match.players) {
      const group: PositionZoneSubject | undefined = table?.shot_contact.find(({ subject }) => subject === playerSubject(player.id));
      const rows = analysis.positions.filter((row) => row.playerId === player.id && row.phase === "shot_contact"
        && row.outcome === "won" && row.zone !== null);
      assert.equal(group?.won.denominator, rows.length);
      assert.ok(rows.every((row) => row.displayName === player.displayName));
    }
    const estimated = match.points.find((point) => point.winner?.status === "estimated");
    assert.ok(estimated);
    assert.ok(analysis.positions.filter((row) => row.pointId === estimated.id).every((row) => row.outcome === null && row.winnerSide === null));
  }
});
