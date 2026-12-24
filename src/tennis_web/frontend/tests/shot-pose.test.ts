import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

import openapi from "../../backend/openapi.json";
import {
  checkShotPoseDetail,
  loadShotPosePages,
  percentile,
  SHOT_POSE_FORM_STROKES,
  SHOT_POSE_MISS_KINDS,
  SHOT_POSE_PAGE_SIZE,
  ShotPoseGenerationMismatch,
  shotPoseCoverage,
  shotPoseGroups,
  shotPoseSequence,
  type ShotPoseDetail,
  type ShotPosePage,
  type ShotPoseRow,
} from "../src/lib/contract/shot-pose";
import { demoMatches } from "../src/lib/demo/generate";
import { demoShotPoseDetail, demoShotPosePage } from "../src/lib/demo/shot-poses";
import { MAX_POSE_FRAMES, poseProblem } from "../src/lib/viz3d/skeleton";

/** A backend page (`test_shot_pose_api.py`) whose summaries the frontend must recompute exactly. */
const PARITY = JSON.parse(readFileSync(new URL("../../tests/shot-pose-parity.json", import.meta.url), "utf8")) as ShotPosePage;

function pageOf(rows: ShotPoseRow[], offset = 0, total = rows.length): ShotPosePage {
  return {
    ...PARITY, rows: rows.slice(offset, offset + SHOT_POSE_PAGE_SIZE), total, offset, limit: SHOT_POSE_PAGE_SIZE,
    coverage: shotPoseCoverage(rows), groups: shotPoseGroups(rows, PARITY.definition),
    unavailableReason: rows.length === 0 ? "shot_pose_requires_extraction" : null,
  };
}

test("shot pose enums and the page limit follow the API", () => {
  const schemas = openapi.components.schemas;
  assert.deepEqual(SHOT_POSE_MISS_KINDS, schemas.ShotPoseOutcomeLabel.properties.missKind.anyOf[0].enum);
  const { parameters } = openapi.paths["/v0/matches/{id}/shot-poses"].get;
  assert.equal(parameters.find((p) => p.name === "limit")?.schema.maximum, SHOT_POSE_PAGE_SIZE);
  assert.deepEqual(Object.keys(PARITY.rows[0]).sort(), [...schemas.ShotPoseRow.required].sort());
  assert.deepEqual(Object.keys(PARITY).sort(), Object.keys(schemas.ShotPosePage.properties).sort());
});

test("percentiles are NumPy's linear percentiles bit for bit", () => {
  assert.deepEqual([25, 50, 75].map((q) => percentile([1, 2, 3, 4], q)), [1.75, 2.5, 3.25]);
  const sorted = [10, 12.3, 14, 14, 16.1, 18];
  // np.percentile(sorted, [25, 75]) interpolates the upper quartile from its upper end.
  assert.equal(percentile(sorted, 25), 12.725000000000001);
  assert.equal(percentile(sorted, 75), 15.575000000000001);
  assert.equal(percentile([7], 50), 7);
});

test("the backend's coverage and groups are the frontend's, exactly", async () => {
  assert.deepEqual(shotPoseGroups(PARITY.rows, PARITY.definition), PARITY.groups);
  assert.deepEqual(shotPoseCoverage(PARITY.rows), PARITY.coverage);
  const loaded = await loadShotPosePages("parity", () => PARITY);
  assert.equal(loaded.rows.length, PARITY.total);
  const success = loaded.groups.find((g) => g.playerId === "b1" && g.stroke === "forehand" && g.outcome === "success");
  assert.deepEqual(success?.trunkLean.distribution, { q1: 12.725000000000001, median: 14, q3: 15.575000000000001 });
  assert.equal(success?.trunkLean.exampleShotId, "s-102");
});

test("pages that disagree with the rows or the match are rejected", async () => {
  await assert.rejects(loadShotPosePages("other", () => PARITY), ShotPoseGenerationMismatch);
  const groups = structuredClone(PARITY.groups);
  groups[2].trunkLean.distribution = { q1: 1, median: 2, q3: 3 };
  await assert.rejects(loadShotPosePages(undefined, () => ({ ...PARITY, groups })), /groups do not match/);
  await assert.rejects(loadShotPosePages(undefined, () => ({ ...PARITY, coverage: { ...PARITY.coverage, byOutcome: {} } })), /coverage/);
  const rows = structuredClone(PARITY.rows);
  rows[0].trunkLean.missingReason = "weak_views";
  await assert.rejects(loadShotPosePages(undefined, () => ({ ...PARITY, rows })), /feature value/);
  const unlabelled = structuredClone(PARITY.rows);
  unlabelled[0].outcome.missKind = "net_error";
  await assert.rejects(loadShotPosePages(undefined, () => ({ ...PARITY, rows: unlabelled })), /outcome label/);
  await assert.rejects(loadShotPosePages(undefined, () => ({ ...PARITY, unavailableReason: "shot_pose_requires_extraction" })), /availability/);
  // The drawn ball and hips must give the distance that is written beside them, from either end.
  const moved = structuredClone(PARITY.rows);
  moved[0].contactForm!.hip[1] -= 0.01;
  await assert.rejects(loadShotPosePages(undefined, () => ({ ...PARITY, rows: moved })), /contact form/);
  const unexplained = structuredClone(PARITY.rows);
  unexplained[0].contactForm!.speedMps = null;
  await assert.rejects(loadShotPosePages(undefined, () => ({ ...PARITY, rows: unexplained })), /contact form/);
  const unnamed = structuredClone(PARITY.rows);
  unnamed[2].contactFormMissingReason = null;
  await assert.rejects(loadShotPosePages(undefined, () => ({ ...PARITY, rows: unnamed })), /contact form/);
  const empty = pageOf([]);
  assert.equal((await loadShotPosePages(undefined, () => empty)).unavailableReason, "shot_pose_requires_extraction");
});

test("rows past the first page are read in order and joined", async () => {
  const rows = Array.from({ length: 501 }, (_, i) => ({ ...PARITY.rows[i % PARITY.rows.length], shotId: `s-${1000 + i}` }));
  const requests: number[][] = [];
  const loaded = await loadShotPosePages(undefined, (offset, limit) => {
    requests.push([offset, limit]);
    return pageOf(rows, offset);
  });
  assert.deepEqual(requests, [[0, 500], [500, 500]]);
  assert.deepEqual(loaded.rows.map((row) => row.shotId), rows.map((row) => row.shotId));
});

test("demo pages follow the contract and show both a distribution and a held miss group", async () => {
  for (const estimationMode of ["strict", "best_estimate"] as const) {
    for (const match of demoMatches(estimationMode)) {
      const loaded = await loadShotPosePages(match.source.generation ?? undefined, (offset, limit) => {
        const page = demoShotPosePage(match.id, offset, limit, estimationMode);
        assert.ok(page);
        return page;
      });
      const shots = new Set(match.points.flatMap((point) => point.shots.map((shot) => shot.id)));
      assert.equal(loaded.rows.length, shots.size);
      assert.ok(loaded.rows.every((row) => shots.has(row.shotId)));
      assert.ok(loaded.rows.some((row) => row.contactForm === null && row.poseMissingReason === null));
      for (const { contactForm, stroke } of loaded.rows) {
        if (contactForm) assert.equal(contactForm.speedMps === null, stroke === "serve_overhead" || stroke === "serve_underhand");
      }
      const players = new Set(match.players.map(({ id }) => id));
      assert.ok(loaded.groups.every((group) => players.has(group.playerId)));
      // Misses are rare in one match, as in the real one: their groups show counts and examples only.
      const form = loaded.groups.filter((group) => group.missKind === null && (SHOT_POSE_FORM_STROKES as readonly string[]).includes(group.stroke));
      assert.ok(form.some((group) => group.outcome === "success" && group.trunkLean.distribution !== null), match.id);
      assert.ok(form.some((group) => group.outcome === "miss" && group.trunkLean.distributionHoldReason === "fewer_than_min_shots"
        && group.trunkLean.exampleShotId !== null), match.id);
    }
  }
  assert.equal(demoShotPosePage("missing", 0, 500), null);
});

test("demo details draw in the 3D view and name why a shot has no skeleton", () => {
  const [match] = demoMatches("strict");
  const page = demoShotPosePage(match.id, 0, 500, "strict");
  assert.ok(page);
  const drawn = page.rows.find((row) => row.sequenceMissingReason === null && row.side !== null && row.frame > 20);
  const held = page.rows.find((row) => row.poseMissingReason !== null);
  assert.ok(drawn && held);
  const detail = demoShotPoseDetail(match.id, drawn.shotId, "strict");
  assert.ok(detail?.sequence);
  checkShotPoseDetail(detail, page.generation);
  const sequence = shotPoseSequence(detail, { label: "成功", color: "#1f77b4", point: { pointId: drawn.pointId, hasVideo: false } });
  assert.ok(!("missingReason" in sequence));
  assert.equal(poseProblem(sequence), null);
  assert.ok(sequence.frames.length <= MAX_POSE_FRAMES);
  assert.equal(sequence.frames[detail.sequence.contactFrame - detail.sequence.startFrame].t, 0);
  assert.equal(sequence.ball?.length, sequence.frames.length);
  const met = page.rows.find((row) => row.contactForm !== null && row.frame > 20) as ShotPoseRow;
  const window = demoShotPoseDetail(match.id, met.shotId, "strict")!.sequence!;
  const index = window.contactFrame - window.startFrame;
  assert.deepEqual(window.ball[index], met.contactForm!.ball);
  assert.ok([0, 1].every((axis) => Math.abs((window.frames[index].joints[11]![axis] + window.frames[index].joints[12]![axis]) / 2 - met.contactForm!.hip[axis]) < 1e-3));
  // The illustrative swing takes the row's posture at the contact.
  const contact = detail.sequence.frames.find((frame) => frame.t === 0)!.joints as [number, number, number][];
  const mid = (a: number, b: number) => contact[a].map((value, axis) => (value + contact[b][axis]) / 2);
  const [hip, shoulder] = [mid(11, 12), mid(5, 6)];
  const lean = Math.acos((shoulder[2] - hip[2]) / Math.hypot(...shoulder.map((value, axis) => value - hip[axis])));
  assert.ok(Math.abs((lean * 180) / Math.PI - (drawn.trunkLean.valueDeg ?? 20)) < 0.05);
  const flexion = [[11, 13, 15], [12, 14, 16]].map(([h, k, a]) => {
    const [u, v] = [h, a].map((j) => contact[j].map((value, axis) => value - contact[k][axis]));
    const cos = u.reduce((sum, value, axis) => sum + value * v[axis], 0) / (Math.hypot(...u) * Math.hypot(...v));
    return 180 - (Math.acos(cos) * 180) / Math.PI;
  });
  assert.ok(flexion.every((value) => Math.abs(value - (drawn.kneeFlexion.valueDeg ?? 35)) < 0.05));
  const none = demoShotPoseDetail(match.id, held.shotId, "strict");
  assert.ok(none);
  checkShotPoseDetail(none);
  assert.deepEqual(shotPoseSequence(none, { label: "x", color: "#000", point: null }), { missingReason: held.poseMissingReason });
  assert.equal(demoShotPoseDetail(match.id, "missing", "strict"), null);
});

test("details whose skeleton disagrees with the shot are rejected", () => {
  const [match] = demoMatches("strict");
  const page = demoShotPosePage(match.id, 0, 500, "strict");
  const row = page?.rows.find((item) => item.sequenceMissingReason === null);
  assert.ok(page && row);
  const detail = demoShotPoseDetail(match.id, row.shotId, "strict") as ShotPoseDetail;
  assert.throws(() => checkShotPoseDetail(detail, "other"), ShotPoseGenerationMismatch);
  assert.throws(() => checkShotPoseDetail({ ...detail, sequence: null }), /missing reason/);
  const shifted = structuredClone(detail);
  shifted.sequence!.frames[0].t += 0.01;
  assert.throws(() => checkShotPoseDetail(shifted), /skeleton/);
});
