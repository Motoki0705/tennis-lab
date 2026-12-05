import assert from "node:assert/strict";
import test from "node:test";

import { COURT } from "../src/lib/court/geometry";
import { devPagesEnabled } from "../src/lib/data/dev-pages";
import { bounceFromLanding, type ShotTrajectory, trajectorySegments } from "../src/lib/viz3d/adapters";
import { type CourtVec3, courtToWorld, NET } from "../src/lib/viz3d/coords";
import { OUTCOME_CATEGORIES } from "../src/lib/viz3d/outcome";
import { panelRect } from "../src/lib/viz3d/panels";
import { summarizeFrames } from "../src/lib/viz3d/perf";
import { densityGrid } from "../src/lib/viz3d/positions";
import { stepId } from "../src/lib/viz3d/selection";
import { groupServes, type ServeItem } from "../src/lib/viz3d/serves";
import {
  bones,
  JOINT_INDEX,
  jointCountOf,
  type PoseSequence,
  poseProblem,
  SMPL_JOINTS,
  SMPL_PARENTS,
  sampleBall,
  samplePose,
} from "../src/lib/viz3d/skeleton";
import { labMatch, labPositions, labServes, labSwings, labTrajectories } from "../src/lib/viz3d/synthetic/lab";
import {
  MAX_TRAJECTORY_LIMIT,
  prepareTrajectories,
  smoothSegment,
  type TrajectoryItem,
  trajectoryProblem,
  type TrajectorySample,
} from "../src/lib/viz3d/trajectories";
import { CAMERA_FOV_DEG, presetPose, type ViewPreset, VIEW_PRESETS } from "../src/lib/viz3d/view";

const CATS = OUTCOME_CATEGORIES;

function item(id: string, segments: TrajectorySample[][], category = "won"): TrajectoryItem {
  return { id, segments, category, bounce: null, point: null, label: id };
}

const arc: TrajectorySample[] = [
  [0, 0, -10, 1],
  [0.1, 0, -7, 2],
  [0.2, 0, -4, 2.6],
  [0.3, 0, -1, 2.5],
];

test("court coordinates map to three.js y-up world as a rotation (lengths and handedness kept)", () => {
  assert.deepEqual(courtToWorld([1, 2, 3]), [1, 3, -2]);
  const ex = courtToWorld([1, 0, 0]);
  const ey = courtToWorld([0, 1, 0]);
  const ez = courtToWorld([0, 0, 1]);
  // x × y must still be z after the mapping.
  const cross = [ex[1] * ey[2] - ex[2] * ey[1], ex[2] * ey[0] - ex[0] * ey[2], ex[0] * ey[1] - ex[1] * ey[0]];
  assert.deepEqual(cross.map((v) => v + 0), ez.map((v) => v + 0));
  assert.equal(NET.heightM, 1.07);
});

test("trajectory problems are detected instead of drawn", () => {
  assert.equal(trajectoryProblem(item("ok", [arc])), null);
  assert.equal(trajectoryProblem(item("a", [])), "no_segments");
  assert.equal(trajectoryProblem(item("b", [[arc[0]]])), "short_segment");
  assert.equal(trajectoryProblem(item("c", [[arc[0], [0.1, NaN, 0, 0]]])), "non_finite");
  assert.equal(trajectoryProblem(item("d", [[arc[1], arc[0]]])), "time_not_increasing");
  assert.equal(trajectoryProblem(item("e", [arc.slice(0, 3), arc.slice(2)])), "segments_overlap");
  assert.equal(trajectoryProblem(item("f", [arc.slice(0, 2), arc.slice(2)])), null);
});

test("prepareTrajectories counts every item it does not draw", () => {
  const items = [item("1", [arc]), item("2", []), item("3", [arc], "lost"), item("4", [arc]), item("5", [arc], "unresolved")];
  const prepared = prepareTrajectories(items, CATS, 2);
  assert.deepEqual(prepared.drawn.map((i) => i.id), ["1", "3"]);
  assert.deepEqual(prepared.invalid, [{ id: "2", problem: "no_segments" }]);
  assert.equal(prepared.overLimit, 2);
  assert.equal(prepared.drawn.length + prepared.invalid.length + prepared.overLimit, items.length);
});

test("prepareTrajectories rejects caller errors", () => {
  assert.throws(() => prepareTrajectories([item("1", [arc]), item("1", [arc])], CATS), /Duplicate/);
  assert.throws(() => prepareTrajectories([item("1", [arc], "nope")], CATS), /unknown category/);
  assert.throws(() => prepareTrajectories([], CATS, 0), /limit/);
  assert.throws(() => prepareTrajectories([], CATS, MAX_TRAJECTORY_LIMIT + 1), /limit/);
  assert.throws(() => prepareTrajectories([], [...CATS, CATS[0]]), /unique/);
});

test("the smooth curve passes through every sample and stays between neighbours", () => {
  const sub = 5;
  const points = smoothSegment(arc, sub);
  assert.equal(points.length, (arc.length - 1) * sub + 1);
  arc.forEach((s, k) => assert.deepEqual(points[k * sub], [s[1], s[2], s[3]]));
  // y increases monotonically along this flight, so the curve must too (no overshoot).
  for (let i = 1; i < points.length; i++) assert.ok(points[i][1] > points[i - 1][1]);
  assert.deepEqual(smoothSegment(arc.slice(0, 2), 2), [[0, -10, 1], [0, -8.5, 1.5], [0, -7, 2]]);
});

function serve(id: string, serveSide: ServeItem["serveSide"], outcome: ServeItem["outcome"]): ServeItem {
  return { id, serveSide, outcome, serveNumber: 1, segments: [arc], bounce: null, point: null, label: id };
}

test("each serve lands in exactly one cell or one unknown count", () => {
  const serves = [
    serve("1", "deuce", "won"),
    serve("2", "deuce", "lost"),
    serve("3", "ad", "won"),
    serve("4", "ad", "won"),
    serve("5", null, "won"),
    serve("6", "ad", null),
    serve("7", null, null),
  ];
  const g = groupServes(serves);
  assert.deepEqual(Object.fromEntries(Object.entries(g.cells).map(([k, v]) => [k, v.map((s) => s.id)])), {
    "deuce-won": ["1"],
    "deuce-lost": ["2"],
    "ad-won": ["3", "4"],
    "ad-lost": [],
  });
  assert.equal(g.sideUnknown, 2);
  assert.equal(g.outcomeUnknown, 1);
});

test("density integrates to one, peaks at the sample and is empty without samples", () => {
  const cellM = 0.25;
  const g = densityGrid([{ x: 1, y: -6 }], { cellM, bandwidthM: 0.8 });
  const total = g.values.reduce((s, v) => s + v, 0) * cellM * cellM;
  assert.ok(Math.abs(total - 1) < 0.02, `integral ${total}`);
  const peak = g.values.indexOf(g.max);
  const px = g.x0 + (peak % g.cols) * cellM;
  const py = g.y0 + Math.floor(peak / g.cols) * cellM;
  assert.ok(Math.hypot(px - 1, py + 6) <= cellM);
  // Two samples share the mass: each kernel integrates to 1/n.
  const two = densityGrid([{ x: 1, y: -6 }, { x: -2, y: 5 }], { cellM, bandwidthM: 0.8 });
  assert.ok(Math.abs(two.max - g.max / 2) < 1e-6);
  const empty = densityGrid([]);
  assert.equal(empty.samples, 0);
  assert.equal(empty.max, 0);
  assert.throws(() => densityGrid([{ x: NaN, y: 0 }]), /finite/);
});

// The body joints and bones of `SMPLH_BODY_JOINT_NAMES` / `SMPLH_SKELETON` in src/utils/schema/player.py.
const PY_SMPLH_SKELETON: [number, number][] = [
  [0, 3], [3, 6], [6, 9], [9, 12], [12, 15],
  [0, 1], [1, 4], [4, 7], [7, 10], [9, 13], [13, 16], [16, 18], [18, 20],
  [0, 2], [2, 5], [5, 8], [8, 11], [9, 14], [14, 17], [17, 19], [19, 21],
];

test("the SMPL skeleton has one parent per joint and matches the Python body schema", () => {
  assert.equal(SMPL_JOINTS.length, 24);
  assert.equal(SMPL_PARENTS.length, 24);
  SMPL_PARENTS.forEach((p, i) => assert.ok(i === 0 ? p === -1 : p >= 0 && p < i));
  const key = (pairs: [number, number][]) => pairs.map(([a, b]) => `${a}-${b}`).sort();
  assert.deepEqual(key(bones(22)), key(PY_SMPLH_SKELETON));
  assert.equal(bones(24).length, 23);
  assert.equal(JOINT_INDEX.right_wrist, 21);
  assert.equal(JOINT_INDEX.left_collar, 13);
  assert.throws(() => jointCountOf(17), /22 or 24/);
});

function seq(frames: PoseSequence["frames"], ball?: PoseSequence["ball"]): PoseSequence {
  return { id: "s", label: "s", side: "A", color: "#000", frames, ball, point: null };
}

test("pose sampling interpolates, keeps missing joints missing and never bridges gaps", () => {
  const j = (z: number): CourtVec3[] => Array.from({ length: 22 }, () => [0, 0, z] as const);
  const missing = j(1).map((p, i) => (i === 5 ? null : p));
  const s = seq([
    { t: 0, joints: j(0) },
    { t: 0.05, joints: missing },
    { t: 0.5, joints: j(2) },
  ]);
  const mid = samplePose(s, 0.025);
  assert.ok(mid);
  assert.equal(mid.joints[0]![2], 0.5);
  assert.equal(mid.joints[5], null);
  assert.equal(mid.present, 21);
  assert.equal(samplePose(s, 0.3), null, "0.45 s between frames is a gap");
  assert.equal(samplePose(s, -0.1), null);
  assert.equal(samplePose(s, 0.5)?.present, 22);
  const withBall = seq(s.frames, [
    { t: 0, position: [0, 0, 1] },
    { t: 0.04, position: [0, 4, 1] },
  ]);
  assert.deepEqual(sampleBall(withBall, 0.01), [0, 1, 1]);
  assert.equal(sampleBall(withBall, 0.2), null);
});

test("pose problems are detected", () => {
  const j = (n: number): CourtVec3[] => Array.from({ length: n }, () => [0, 0, 1] as const);
  assert.equal(poseProblem(seq([])), "no_frames");
  assert.equal(poseProblem(seq([{ t: 0, joints: j(17) }])), "joint_count");
  assert.equal(poseProblem(seq([{ t: 0, joints: j(22) }, { t: 0.1, joints: j(24) }])), "mixed_joint_count");
  assert.equal(poseProblem(seq([{ t: 0.1, joints: j(22) }, { t: 0.1, joints: j(22) }])), "time_not_increasing");
  assert.equal(poseProblem(seq([{ t: 0, joints: [[0, NaN, 0], ...j(21)] }])), "non_finite");
  assert.equal(poseProblem(seq([{ t: 0, joints: j(24) }])), null);
});

/** Projects a court point into normalised device coordinates for a camera pose. */
function project(pose: { position: CourtVec3; target: CourtVec3 }, p: CourtVec3, aspect: number) {
  const sub = (a: CourtVec3, b: CourtVec3): CourtVec3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
  const norm = (a: CourtVec3): CourtVec3 => {
    const n = Math.hypot(...a);
    return [a[0] / n, a[1] / n, a[2] / n];
  };
  const crossV = (a: CourtVec3, b: CourtVec3): CourtVec3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const dotV = (a: CourtVec3, b: CourtVec3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const f = norm(sub(pose.target, pose.position));
  const r = norm(crossV(f, [0, 0, 1]));
  const u = crossV(r, f);
  const v = sub(p, pose.position);
  const depth = dotV(v, f);
  const tanV = Math.tan((CAMERA_FOV_DEG * Math.PI) / 360);
  return { x: dotV(v, r) / (depth * tanV * aspect), y: dotV(v, u) / (depth * tanV), depth, right: r };
}

test("every preset keeps the whole court in view at phone and desktop aspects", () => {
  const corners: CourtVec3[] = [];
  for (const x of [-COURT.doublesHalfWidth, COURT.doublesHalfWidth])
    for (const y of [-COURT.halfLength - 0.6, COURT.halfLength + 0.6]) for (const z of [0, 1.07]) corners.push([x, y, z]);
  for (const aspect of [0.45, 0.8, 1.6, 2.4]) {
    for (const { id } of VIEW_PRESETS) {
      const pose = presetPose(id as ViewPreset, aspect);
      assert.ok(pose.position[2] > 0, `${id} camera is above the ground`);
      for (const c of corners) {
        const q = project(pose, c, aspect);
        assert.ok(q.depth > 0 && Math.abs(q.x) <= 1 && Math.abs(q.y) <= 1, `${id} @${aspect}: ${c} at ${q.x.toFixed(2)},${q.y.toFixed(2)}`);
      }
    }
  }
  // Views keep the conventions of the 2D map and the labels.
  assert.ok(presetPose("behind_a", 1.6).position[1] < -COURT.halfLength);
  assert.ok(presetPose("behind_b", 1.6).position[1] > COURT.halfLength);
  const top = presetPose("top", 1.6);
  assert.ok(project(top, [0, -COURT.halfLength, 0], 1.6).y < project(top, [0, COURT.halfLength, 0], 1.6).y, "top view: pair A at the bottom");
});

test("a focused preset keeps the player in view", () => {
  const focus = { target: [2, -10, 1] as const, radius: 1.25 };
  for (const aspect of [0.5, 1.8]) {
    const pose = presetPose("side", aspect, focus);
    for (const c of [[2, -10, 0], [2, -10, 2.2], [3.2, -8.8, 0]] as CourtVec3[]) {
      const q = project(pose, c, aspect);
      assert.ok(Math.abs(q.x) <= 1 && Math.abs(q.y) <= 1);
    }
  }
});

test("panels split the canvas with gaps and cover it", () => {
  const layout = { cols: 2, rows: 2, gapPx: 6 };
  const a = panelRect(layout, 806, 406, 0);
  const d = panelRect(layout, 806, 406, 3);
  assert.deepEqual(a, { x: 0, y: 0, w: 400, h: 200 });
  assert.deepEqual(d, { x: 406, y: 206, w: 400, h: 200 });
});

test("helpers: stepping, frame summary, adapters and the dev page gate", () => {
  assert.equal(stepId(["a", "b", "c"], null, 1), "a");
  assert.equal(stepId(["a", "b", "c"], null, -1), "c");
  assert.equal(stepId(["a", "b", "c"], "c", 1), "a");
  assert.equal(stepId(["a", "b", "c"], "a", -1), "c");
  assert.equal(stepId([], null, 1), null);

  const s = summarizeFrames([16, 16, 17, 33, NaN, 0]);
  assert.ok(s);
  assert.equal(s.frames, 4);
  assert.equal(s.p50Ms, 16);
  assert.equal(s.maxMs, 33);
  assert.ok(Math.abs(s.fps - 4000 / 82) < 1e-9);
  assert.equal(summarizeFrames([]), null);

  const t: ShotTrajectory = {
    version: "shot_trajectory.v1",
    coordinateSystem: "court_pair_a_negative_y",
    input: { sceneSchemaVersion: 1, sceneSha256: "x", geometryVersion: "x", observationSha256: null },
    sourceKind: "observed",
    segments: [[[0, 0, -10, 1], [0.1, 0, -8, 1.5]]],
  };
  assert.deepEqual(trajectorySegments(t), t.segments);
  assert.throws(() => trajectorySegments({ ...t, version: "shot_trajectory.v2" as "shot_trajectory.v1" }), /version/);
  assert.throws(() => trajectorySegments({ ...t, coordinateSystem: "other" as "court_pair_a_negative_y" }), /coordinate/);
  assert.equal(bounceFromLanding(null), null);
  assert.deepEqual(bounceFromLanding({ x: 1, y: 2, source: "estimated", call: "out" }), { x: 1, y: 2, call: "out", source: "estimated" });

  assert.equal(devPagesEnabled("demo"), true);
  assert.equal(devPagesEnabled("api"), false);
});

test("synthetic lab data is deterministic and valid for the parts", () => {
  const trajectories = labTrajectories();
  assert.deepEqual(labTrajectories(), trajectories);
  const all = [...trajectories.A.items, ...trajectories.B.items, ...trajectories.unknown.items];
  assert.ok(all.length >= 100, "enough trajectories to test 100 at once");
  for (const i of all) assert.equal(trajectoryProblem(i), null, i.id);
  assert.ok(all.some((i) => i.segments.length > 1), "some flights have a tracking gap");
  assert.ok(trajectories.A.missing.length > 0, "some shots have no trajectory");
  // Every shot links to its own point, and says whether that point has a video.
  const points = new Map(labMatch().points.map((p) => [p.id, p]));
  for (const i of all) {
    assert.ok(i.point, i.id);
    const point = points.get(i.point.pointId);
    assert.ok(point && i.id.startsWith(`${point.id}-`), i.id);
    assert.equal(i.point.hasVideo, point.media.videoAvailable);
  }
  // Pair A hits from its own end towards pair B.
  for (const i of trajectories.A.items) assert.ok(i.segments[0][0][2] < 1.5, i.id);

  const serves = labServes();
  for (const s of [...serves.A, ...serves.B]) assert.equal(trajectoryProblem({ ...s, category: "won" }), null);
  // Pair A faces +y, so its right (deuce) half is x > 0 and the serve goes across.
  for (const s of serves.A.filter((s) => s.serveSide === "deuce" && s.bounce?.call === "in")) {
    const start = s.segments[0][0];
    assert.ok(start[1] > 0 && start[2] < -COURT.halfLength, s.id);
    assert.ok(s.bounce!.x < 0 && s.bounce!.y > 0 && s.bounce!.y < COURT.serviceLineFromNet, s.id);
  }

  const positions = labPositions();
  assert.ok(positions.samples.some((p) => p.quality === "estimated"));
  assert.ok(positions.missing.length > 0);
  for (const p of positions.samples) assert.ok(p.side === "A" ? p.y < 0 : p.y > 0, p.id);

  for (const swing of labSwings()) {
    assert.equal(poseProblem(swing), null, swing.id);
    // Rigid segments: the thigh keeps its length through the swing.
    const lengths = swing.frames.map((f) => {
      const a = f.joints[JOINT_INDEX.right_hip]!;
      const b = f.joints[JOINT_INDEX.right_knee]!;
      return Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
    });
    assert.ok(Math.max(...lengths) - Math.min(...lengths) < 0.01, `${swing.id} thigh ${Math.min(...lengths)}..${Math.max(...lengths)}`);
    for (const f of swing.frames) for (const j of f.joints) if (j) assert.ok(j[2] > -0.01, "no joint below the ground");
  }
  assert.ok(labSwings()[1].frames.some((f) => f.joints.includes(null)), "the late swing has occluded joints");
});
