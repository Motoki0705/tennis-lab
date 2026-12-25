import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

import { playerSubject } from "../src/lib/contract/metric-subject";
import { checkServeAnalysis, serveConditionKey, serveMetricSpecs, type ServeMetricGroup } from "../src/lib/contract/serve-analysis";
import type { MetricCell, ServeAnalysis, ServeAnalysisRow } from "../src/lib/contract/types";
import { serveSample } from "../src/lib/demo/analytics-rules";
import { demoMatches, demoServeAnalysis } from "../src/lib/demo/generate";

const [match] = demoMatches();
const fixture = demoServeAnalysis(match.id);
assert.ok(fixture);
const response: ServeAnalysis = fixture;

test("the wire response has no page parameters or metadata and the demo fills the required fields", () => {
  const openapi = JSON.parse(readFileSync(new URL("../../backend/openapi.json", import.meta.url), "utf8"));
  const endpoint = openapi.paths["/v0/matches/{id}/serves"].get;
  assert.deepEqual(endpoint.parameters.map(({ name, in: location }: { name: string; in: string }) => [name, location]), [
    ["id", "path"], ["estimationMode", "query"],
  ]);
  assert.equal(endpoint.responses["200"].content["application/json"].schema.$ref, "#/components/schemas/ServeAnalysis");
  const schema = openapi.components.schemas;
  const sameKeys = (obj: object, required: string[]) => assert.deepEqual(Object.keys(obj).sort(), [...required].sort());
  sameKeys(response, schema.ServeAnalysis.required);
  for (const row of response.serves) {
    assert.ok(!schema.ServeAnalysisRow.required.includes("practicalPopulation"));
    sameKeys(row, [...schema.ServeAnalysisRow.required, "practicalPopulation"]);
    assert.ok(row.practicalPopulation);
    sameKeys(row.practicalPopulation, schema.PracticalServePopulation.required);
    sameKeys(row.outcome, schema.ServeAnalysisOutcome.required);
    sameKeys(row.evidence, schema.ServeEvidence.required);
  }
  const [speed, t, body, wide, overhead, underhand] = serveMetricSpecs("ad", "lost").map(({ bins }) => serveConditionKey(bins));
  assert.equal(speed, "serve_side=ad&point_outcome=lost");
  assert.deepEqual([t, body, wide], ["t", "body", "wide"].map((course) => `${speed}&serve_course=${course}`));
  assert.deepEqual([overhead, underhand], ["overhead", "underhand"].map((type) => `${speed}&serve_type=serve_${type}`));
});

test("demo serves cover the same attempts, points and generation as match details", () => {
  for (const demo of demoMatches()) {
    const analysis = demoServeAnalysis(demo.id);
    assert.ok(analysis);
    const table = checkServeAnalysis(demo, analysis);
    assert.ok(table);
    assert.equal(analysis.metrics.length, 24 * (2 + demo.players.length));
    for (const player of demo.players) {
      const group: ServeMetricGroup | undefined = table[playerSubject(player.id)].find(({ serveSide, outcome }) => serveSide === "deuce" && outcome === "won");
      const measured: ServeAnalysisRow[] = analysis.serves.filter((row) => row.playerId === player.id && row.serveSide === "deuce"
        && row.pointOutcome === "won" && (row.result === "in" || row.result === "fault") && row.speedKmh !== null);
      assert.equal(group?.speed.evidence.practical.denominator, measured.length, player.id);
      assert.ok(measured.every((row) => row.displayName === player.displayName));
    }
    for (const side of ["A", "B"] as const) {
      assert.equal(table[side].length, 4);
      assert.ok(table[side].every((group) => group.breakdown.length === 5));
    }
    const expected = demo.points.flatMap((point) => point.shots.filter((shot) => shot.role === "serve")
      .map((shot, i) => [point.id, shot.id, i + 1]));
    assert.deepEqual(analysis.serves.map((row) => [row.pointId, row.shotId, row.serveNumber]), expected);
    assert.ok(analysis.serves.some((row) => row.trajectory === null && row.trajectoryMissingReason));
    const estimated = demo.points.find((point) => point.winner?.status === "estimated");
    assert.ok(estimated);
    const held = analysis.serves.find((row) => row.pointId === estimated.id);
    assert.equal(held?.pointOutcome, null);
    assert.equal(held?.pointOutcomeMissingReason, "human_winner_not_confirmed");
  }
  assert.equal(demoServeAnalysis("no-such-match"), null);
});

test("a course's source in a serve row must agree with the saved practical cell", () => {
  const changed = structuredClone(response);
  const row = changed.serves.find((item) => item.practicalCourse !== null
    && item.practicalPopulation?.serveSide && item.practicalPopulation.pointOutcome);
  assert.ok(row);
  row.practicalCourseSources.push("measured_estimate");
  assert.throws(() => checkServeAnalysis(demoMatches()[0], changed), /Serve rows disagree with the practical serve.course_share/);
});

test("the first serves marked in the rows must be those of the player's saved first-serve rate", () => {
  const marks = response.serves.flatMap((row) => row.practicalPopulation?.firstServe ?? []);
  const [{ playerId }] = marks;
  const own = marks.filter((serve) => serve.playerId === playerId);
  const firstIn = own.filter(({ result }) => result === "in").length;
  // The demo's own rate has no evidence, so add one as the API sends it.
  const [{ evidence, ...cell }] = response.metrics;
  assert.ok(evidence?.practical);
  const check = (numerator: number, denominator: number, serves = response.serves) => {
    const practical = { ...evidence.practical!, numerator, denominator };
    const rate: MetricCell = { ...cell, metricId: "serve.first_in_rate", side: null, playerId, condition: null, evidence: { ...evidence, practical } };
    return checkServeAnalysis({ ...match, metrics: [...match.metrics, rate] }, { ...response, serves });
  };
  assert.ok(check(firstIn, own.length));
  const disagree = /Serve rows disagree with the practical serve.first_in_rate/;
  assert.throws(() => check(firstIn - 1, own.length), disagree);
  assert.throws(() => check(firstIn, own.length + 1), disagree);
  // An API from before the marks must not show "no first serve".
  const older = structuredClone(response.serves);
  for (const { practicalPopulation } of older) delete (practicalPopulation as { firstServe?: unknown }).firstServe;
  assert.throws(() => check(firstIn, own.length, older), disagree);
});

test("independently deserialized match and endpoint payloads agree, while stale and partial results fail", () => {
  const received = JSON.parse(JSON.stringify(response)) as ServeAnalysis;
  received.metrics.reverse();
  assert.ok(checkServeAnalysis(match, received));
  assert.throws(() => checkServeAnalysis(match, { ...received, matchId: "m-2" }), /does not match/);
  assert.throws(() => checkServeAnalysis(match, { ...received, generation: "rotated" }), /does not match/);
  const paged = { ...received, offset: 0, limit: 10, total: received.serves.length };
  assert.throws(() => checkServeAnalysis(match, paged), /unpaginated/);
  assert.throws(() => checkServeAnalysis(match, { ...received, serves: received.serves.slice(1) }), /candidates.*rows/);
  assert.throws(() => checkServeAnalysis(match, { ...received, metrics: received.metrics.slice(1) }), /Missing serve metric/);
  assert.throws(() => checkServeAnalysis(match, { ...received, metrics: [...received.metrics, received.metrics[0]] }), /duplicated/);
  const [saved, ...rest] = received.metrics;
  const changed = { ...saved, value: { kind: "reference", value: 0.43, numerator: 3, denominator: 7, unresolved: 1 } } as const;
  assert.throws(() => checkServeAnalysis(match, { ...received, metrics: [changed, ...rest] }), /differs from match detail/);
});

test("an older generation may lack serve cells entirely, but partial definitions are an error", () => {
  const ids = new Set(response.metrics.map((cell) => cell.metricId));
  const old = { ...match, metrics: match.metrics.filter((cell) => !ids.has(cell.metricId)),
    metricDefinitions: match.metricDefinitions.filter((def) => !ids.has(def.id)) };
  assert.equal(checkServeAnalysis(old, { ...response, metrics: [] }), null);
  assert.throws(() => checkServeAnalysis({ ...old, metricDefinitions: match.metricDefinitions }, { ...response, metrics: [] }), /Missing serve metric/);
});

test("point references, duplicate IDs and inconsistent missing reasons fail with the field named", () => {
  const [row, ...rest] = response.serves;
  const check = (patch: Partial<ServeAnalysisRow>) => checkServeAnalysis(match, { ...response, serves: [{ ...row, ...patch }, ...rest] });
  assert.throws(() => check({ pointId: "no-such-point" }), /does not list/);
  assert.throws(() => check({ id: rest[0].id }), /duplicate serve ID/);
  assert.throws(() => check({ serveNumber: null, serveNumberMissingReason: null }), /serveNumber/);
  assert.throws(() => check({ pointOutcome: null, pointOutcomeMissingReason: "" }), /pointOutcome/);
  assert.throws(() => check({ playerId: null, playerMissingReason: null }), /playerId/);
  assert.throws(() => check({ trajectory: null, trajectoryMissingReason: null }), /trajectory/);
  assert.throws(() => check({ course: "wide", courseMissingReason: "contact_x_missing" }), /course/);
  assert.throws(() => check({ outcome: { result: null, kind: "confirmed", holdReason: null, source: null } }), /result confirmation/);
});

test("serve statistics exclude lets and known outsiders before holding missing facts, and keep both attempts", () => {
  const [speed, ...breakdown] = serveMetricSpecs("deuce", "won");
  const wide = breakdown.find((spec) => spec.id === "serve.course_share" && spec.bins.serve_course === "wide");
  assert.ok(wide);
  const row: ServeAnalysisRow = { ...response.serves[0], serverTeam: "A", serveSide: "deuce", serveSideMissingReason: null,
    pointOutcome: "won", pointOutcomeMissingReason: null, result: "in", resultMissingReason: null, serveNumber: 2,
    speedKmh: 108, speedMissingReason: null, course: "wide", courseMissingReason: null };
  assert.deepEqual(serveSample(row, "A", speed), { kind: "counted", hit: true, measurement: 108, reference: true });
  assert.deepEqual(serveSample({ ...row, serveNumber: 1, result: "fault", course: "body" }, "A", wide),
    { kind: "counted", hit: false, measurement: null, reference: true });
  const estimated: ServeAnalysisRow = {
    ...row, result: null, resultMissingReason: "serve_result_unresolved",
    course: null, courseMissingReason: "serve_landing_estimated",
    practicalCourse: "wide", practicalCourseSources: ["estimated_landing"],
  };
  assert.deepEqual(serveSample(estimated, "A", wide), { kind: "unknown", reason: "serve_result_unresolved" });
  assert.deepEqual(serveSample(estimated, "A", wide, true),
    { kind: "counted", hit: true, measurement: null, reference: true, sources: ["estimated_landing"] });
  for (const practical of [false, true]) {
    const player = playerSubject("fixture-server");
    assert.deepEqual(serveSample({ ...estimated, playerId: "other-server", playerMissingReason: null }, player, wide, practical),
      { kind: "excluded", reason: "other_player" });
    assert.deepEqual(serveSample({ ...estimated, playerId: null, playerMissingReason: "reviewed_server_player_conflict" }, player, wide, practical),
      { kind: "unknown", reason: "reviewed_server_player_conflict" });
  }
  assert.deepEqual(serveSample({ ...row, result: "let" }, "B", speed), { kind: "excluded", reason: "service_let" });
  assert.deepEqual(serveSample({ ...row, speedKmh: null, speedMissingReason: "outgoing_speed_unavailable" }, "B", speed),
    { kind: "excluded", reason: "other_service_team" });
  assert.deepEqual(serveSample({ ...row, serveSide: "ad", pointOutcome: null, pointOutcomeMissingReason: "human_winner_not_confirmed" }, "A", speed),
    { kind: "excluded", reason: "outside_serve_condition" });
  assert.deepEqual(serveSample({ ...row, speedKmh: null, speedMissingReason: "outgoing_speed_unavailable" }, "A", speed),
    { kind: "unknown", reason: "outgoing_speed_unavailable" });
});
