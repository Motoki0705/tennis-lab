import assert from "node:assert/strict";
import test from "node:test";

import { COURT } from "../src/lib/court/geometry";
import { devPagesEnabled } from "../src/lib/data/dev-pages";
import type { ShotTrajectory } from "../src/lib/contract/types";
import { bounceFromLanding, courtSide, positionQuality, sideLabelsOf, trajectorySegments } from "../src/lib/viz3d/adapters";
import { backViewBox, backViewFrame, backX } from "../src/lib/viz3d/back-view";
import { type CourtVec3, courtToWorld, NET, STAGE_GROUND } from "../src/lib/viz3d/coords";
import { COURT_LIMIT_M, courtFrame, groundAround } from "../src/lib/viz3d/court-frame";
import { LANDING_CALL, landingMark } from "../src/lib/viz3d/landing";
import { OUTCOME_CATEGORIES } from "../src/lib/viz3d/outcome";
import { NEUTRAL, OUT_MARK } from "../src/lib/viz3d/palette";
import { type PanelView, panelPoint, panelRect } from "../src/lib/viz3d/panels";
import { FrameMeter, summarizeFrames } from "../src/lib/viz3d/perf";
import {
  countByQuality,
  DENSITY_FLOOR,
  densityBySide,
  densityCells,
  densityGrid,
  MAX_POSITION_GROUPS,
  MAX_POSITION_LIMIT,
  positionFrame,
  type PositionSample,
  preparePositions,
} from "../src/lib/viz3d/positions";
import { stepId } from "../src/lib/viz3d/selection";
import { groupServes, layoutServes, serveToTrajectory, type ServeItem } from "../src/lib/viz3d/serves";
import {
  advancePlayback,
  alignTo,
  anchorOf,
  ballTrail,
  COCO17_JOINTS,
  FRAME_TIME_TOLERANCE,
  framePosition,
  jointIndex,
  MAX_POSE_FRAMES,
  nearestStep,
  playbackClock,
  PLAYBACK_SPEEDS,
  type PoseSequence,
  poseFocus,
  poseHeightRange,
  poseLayout,
  poseProblem,
  poseTimeline,
  SKELETONS,
  type SkeletonKind,
  SMPL_JOINTS,
  SMPL_PARENTS,
  sampleBall,
  samplePose,
  stepDurations,
  visibleGhostTimes,
} from "../src/lib/viz3d/skeleton";
import { labMatch, labPositions, labServes, labSwings, labTrajectories, LONE_FRAME } from "../src/lib/viz3d/synthetic/lab";
import { POSITION_PHASES } from "../src/lib/viz3d/synthetic/positions";
import { syntheticSwing } from "../src/lib/viz3d/synthetic/poses";
import {
  countHighlightSegments,
  countLineSegments,
  focusedItem,
  HIGHLIGHT_SEGMENT_RESERVE,
  isolatedPoints,
  LINE_SEGMENT_BUDGET,
  MAX_TRAJECTORY_LIMIT,
  MAX_TRAJECTORY_SAMPLES,
  prepareTrajectories,
  problemCounts,
  smoothedRuns,
  smoothSegment,
  subdivisionsFor,
  TRAJECTORY_SEGMENT_BUDGET,
  type TrajectoryItem,
  trajectoryFrame,
  trajectoryLook,
  trajectoryProblem,
  type TrajectorySample,
} from "../src/lib/viz3d/trajectories";
import {
  CAMERA_FOV_DEG,
  clampOrbitTarget,
  courtFocus,
  ORBIT_DISTANCE_M,
  orbitLimits,
  poseDistance,
  presetPose,
  type ViewFocus,
  type ViewPreset,
  VIEW_PRESETS,
} from "../src/lib/viz3d/view";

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
  assert.equal(trajectoryProblem(item("b", [[arc[0]]])), "no_line", "a single sample has no line to draw");
  assert.equal(trajectoryProblem(item("b2", [[arc[0]], arc.slice(1)])), null, "an isolated contact does not spoil the rest");
  assert.equal(trajectoryProblem(item("b3", [arc.slice(0, 2), []])), "empty_segment");
  assert.equal(trajectoryProblem(item("c", [[arc[0], [0.1, NaN, 0, 0]]])), "non_finite");
  assert.equal(trajectoryProblem(item("d", [[arc[1], arc[0]]])), "time_not_increasing");
  assert.equal(trajectoryProblem(item("e", [arc.slice(0, 3), arc.slice(2)])), "segments_overlap");
  assert.equal(trajectoryProblem(item("f", [arc.slice(0, 2), arc.slice(2)])), null);
  const long: TrajectorySample[] = Array.from({ length: MAX_TRAJECTORY_SAMPLES + 1 }, (_, i) => [i * 0.01, 0, -10 + i * 0.1, 1]);
  assert.equal(trajectoryProblem(item("g", [long])), "too_many_samples");
  assert.equal(trajectoryProblem(item("h", [long.slice(0, MAX_TRAJECTORY_SAMPLES)])), null);
});

test("a trajectory split by lost frames draws each piece and counts the isolated samples (#3590's shape)", () => {
  // As analytics/geometry.py returns it: the contact alone, frames lost, then two runs with a one-sample run between.
  const trajectory: ShotTrajectory = {
    version: "shot_trajectory.v1",
    coordinateSystem: "court_pair_a_negative_y",
    input: { sceneSchemaVersion: 1, sceneSha256: "x", geometryVersion: "x", observationSha256: null },
    sourceKind: "observed",
    segments: [
      [[0, 1, -11, 1]],
      [[0.2, 1, -8, 2], [0.27, 1, -6.5, 2.3], [0.33, 1, -5, 2.5]],
      [[0.47, 1, -2, 2.4]],
      [[0.6, 1, 1, 2], [0.67, 1, 2.5, 1.6], [0.73, 1, 4, 1.1]],
    ],
  };
  const split = item("split", trajectorySegments(trajectory));
  assert.equal(trajectoryProblem(split), null);
  const prepared = prepareTrajectories([split, item("whole", [arc])], CATS);
  assert.deepEqual(prepared.drawn.map((i) => i.id), ["split", "whole"], "not dropped as an error");
  assert.equal(prepared.isolatedPoints, 2);
  assert.equal(isolatedPoints(split), 2);
  const runs = smoothedRuns(split, 4);
  assert.equal(runs.length, 2, "one line per piece of two or more samples");
  // Each line starts and ends on its own piece: nothing bridges the lost frames.
  assert.deepEqual(runs[0][0], [1, -8, 2]);
  assert.deepEqual(runs[0][runs[0].length - 1], [1, -5, 2.5]);
  assert.deepEqual(runs[1][0], [1, 1, 2]);
  assert.deepEqual(runs[1][runs[1].length - 1], [1, 4, 1.1]);
  assert.equal(countLineSegments([split], 4), (2 + 2) * 4);
  // Only isolated samples: nothing to draw as a line, counted with its reason.
  const dots = prepareTrajectories([item("dots", [[arc[0]], [arc[2]]])], CATS);
  assert.deepEqual(dots.invalid, [{ id: "dots", problem: "no_line" }]);
  assert.deepEqual(problemCounts(dots.invalid), [{ reason: "線にできる区間がない（1点だけの区間のみ）", count: 1 }]);
});

/**
 * The line segments a display builds: every panel's lines at the shared
 * smoothing, plus the highlight of the item each panel's layer focuses (as
 * `TrajectoryLayer` picks it).
 */
function displaySegments(panels: readonly (readonly TrajectoryItem[])[], selectedId: string | null, hoveredId: string | null): number {
  const look = trajectoryLook(panels.flat());
  let total = 0;
  for (const items of panels) {
    total += countLineSegments(items, look.subdivisions);
    const focus = focusedItem(items, selectedId, hoveredId);
    if (focus !== null) total += countHighlightSegments(items[focus]);
  }
  return total;
}

test("the line segments of a whole display stay within one budget, however the panels split them", () => {
  // Ends above the ground, so the highlight has its drop lines too.
  const full: TrajectorySample[] = Array.from({ length: MAX_TRAJECTORY_SAMPLES }, (_, i) => [i * 0.01, 0, -10 + i * 0.1, 1]);
  assert.equal(countHighlightSegments(item("h", [full])), HIGHLIGHT_SEGMENT_RESERVE, "the reserve is the longest item's highlight");
  assert.equal(LINE_SEGMENT_BUDGET + HIGHLIGHT_SEGMENT_RESERVE, TRAJECTORY_SEGMENT_BUDGET);
  // 300 serves of the most samples, spread evenly over the four cells (the review's case).
  const sides = ["deuce", "ad"] as const;
  const outcomes = ["won", "lost"] as const;
  const serves: ServeItem[] = Array.from({ length: 300 }, (_, i) => ({
    ...serve(`s${i}`, sides[i % 2], outcomes[Math.floor(i / 2) % 2]),
    segments: [full],
  }));
  for (const display of ["grid", "overlay"] as const) {
    const layout = layoutServes(serves, { display, serveNumber: "all", serveSide: "all" });
    const all = layout.panels.flatMap((p) => p.items);
    const look = trajectoryLook(all);
    const total = layout.panels.reduce((n, p) => n + countLineSegments(p.items, look.subdivisions), 0);
    assert.ok(total <= LINE_SEGMENT_BUDGET, `${display}: ${total} segments`);
    // Selected, hovered, or both (the selection wins): one highlight, within the whole budget.
    const panels = layout.panels.map((p) => p.items);
    const [a, b] = [all[0].id, all[all.length - 1].id];
    for (const [selected, hovered] of [[a, null], [null, b], [a, b]] as const) {
      const n = displaySegments(panels, selected, hovered);
      assert.ok(n > total && n <= TRAJECTORY_SEGMENT_BUDGET, `${display} selected ${selected} hovered ${hovered}: ${n} segments`);
    }
    if (display === "grid") {
      // Choosing the smoothing per panel, as before, would build several times the budget.
      const perPanel = layout.panels.reduce((n, p) => n + countLineSegments(p.items, trajectoryLook(p.items).subdivisions), 0);
      assert.ok(perPanel > TRAJECTORY_SEGMENT_BUDGET, `per panel: ${perPanel}`);
    }
  }
  // Even at the highest limit the drawn samples fit the budget at one segment per interval; the rest are over the limit.
  const items = Array.from({ length: MAX_TRAJECTORY_LIMIT }, (_, i) => item(String(i), [full]));
  const prepared = prepareTrajectories(items, CATS, MAX_TRAJECTORY_LIMIT);
  const look = trajectoryLook(prepared.drawn);
  assert.equal(look.subdivisions, 1);
  assert.ok(countLineSegments(prepared.drawn, look.subdivisions) <= LINE_SEGMENT_BUDGET);
  assert.equal(prepared.drawn.length + prepared.overLimit, items.length);
  assert.equal(prepared.drawn.length, Math.floor(LINE_SEGMENT_BUDGET / (MAX_TRAJECTORY_SAMPLES - 1)));
  for (const [selected, hovered] of [["0", null], [null, "1"]] as const) {
    const n = displaySegments([prepared.drawn], selected, hovered);
    assert.ok(n <= TRAJECTORY_SEGMENT_BUDGET, `the most lines with a highlight: ${n} segments`);
  }
  // Small inputs keep the preferred smoothing.
  assert.equal(subdivisionsFor([item("a", [arc])], 6), 6);
  assert.equal(trajectoryLook([item("a", [arc])]).subdivisions, 6);
  assert.equal(subdivisionsFor([], 5), 5);
});

test("landing marks show the source as the fill and the call as the shape and colour", () => {
  const styles = new Set<string>();
  for (const source of ["observed", "estimated"] as const)
    for (const call of ["in", "out", "unknown"] as const) {
      const m = landingMark({ x: 0, y: 5, source, call });
      assert.equal(m.filled, source === "observed", `${source} ${call}`);
      assert.equal(m.shape, LANDING_CALL[call].shape);
      styles.add(JSON.stringify(m));
    }
  assert.equal(styles.size, 6, "every source and call reads differently");
  // An observed landing without a call (#3590 reports the two separately) is filled, grey and not a circle.
  assert.deepEqual(landingMark({ x: 0, y: 5, source: "observed", call: "unknown" }), { shape: "diamond", filled: true, color: NEUTRAL });
  assert.deepEqual(landingMark({ x: 0, y: 5, source: "estimated", call: "out" }), { shape: "square", filled: false, color: OUT_MARK });
  assert.deepEqual(landingMark({ x: 0, y: 5, source: "estimated", call: "in" }), { shape: "circle", filled: false, color: null });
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

function serve(id: string, serveSide: ServeItem["serveSide"], outcome: ServeItem["outcome"], serveNumber: 1 | 2 = 1): ServeItem {
  return { id, serveSide, outcome, serveNumber, segments: [arc], bounce: null, point: null, label: id };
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

test("both serve displays apply the drawing limit and count every serve once", () => {
  const sides = ["deuce", "ad", null] as const;
  const outcomes = ["won", "lost", null] as const;
  const serves: ServeItem[] = Array.from({ length: 60 }, (_, i) =>
    serve(`s${i}`, sides[i % 3], outcomes[Math.floor(i / 3) % 3], i % 4 === 0 ? 2 : 1),
  );
  serves.push({ ...serve("bad", "deuce", "won"), segments: [] });
  serves.push({ ...serve("missing", "deuce", "won"), segments: [], trajectoryMissingReason: "ボールを追えなかった" });
  const sum = (c: ReturnType<typeof layoutServes>["counts"]) =>
    c.drawn + c.hiddenByFilter + c.sideUnknown + c.outcomeUnknown + c.missing + c.invalid + c.overLimit;
  for (const display of ["grid", "overlay"] as const) {
    for (const limit of [5, 300]) {
      for (const serveNumber of ["all", 1] as const) {
        const layout = layoutServes(serves, { display, serveNumber, serveSide: "all", limit });
        const drawnInPanels = layout.panels.flatMap((p) => p.items);
        assert.equal(drawnInPanels.length, layout.counts.drawn, `${display} ${limit}`);
        assert.ok(layout.counts.drawn <= limit, `${display}: the limit is applied`);
        assert.equal(layout.counts.total, serves.length);
        assert.equal(sum(layout.counts), serves.length, `${display} ${limit} ${serveNumber}: every serve counted once`);
        assert.equal(layout.counts.invalid, 1);
        assert.deepEqual(layout.problems, [{ reason: "点列がない", count: 1 }]);
        assert.deepEqual(layout.missing, [{ reason: "ボールを追えなかった", count: 1 }]);
        assert.equal(new Set(drawnInPanels.map((i) => i.id)).size, drawnInPanels.length);
      }
    }
    const capped = layoutServes(serves, { display, serveNumber: "all", serveSide: "all", limit: 5 });
    assert.equal(capped.counts.drawn, 5);
    // Only 28 of the 60 drawable attempts have both a serve side and a confirmed winner.
    assert.equal(capped.counts.overLimit, display === "grid" ? 23 : 55);
  }
  const grid = layoutServes(serves, { display: "grid", serveNumber: "all", serveSide: "all" });
  assert.equal(grid.panels.length, 4);
  for (const p of grid.panels)
    for (const i of p.items) {
      const s = serves.find((x) => x.id === i.id)!;
      assert.equal(p.key, `${s.serveSide}-${s.outcome}`, "a drawn serve sits in its own cell");
    }
  // The side filter is an overlay control; the grid always shows both sides.
  const ad = layoutServes(serves, { display: "overlay", serveNumber: "all", serveSide: "ad" });
  assert.ok(ad.panels[0].items.every((i) => serves.find((x) => x.id === i.id)!.serveSide === "ad"));
  assert.equal(layoutServes(serves, { display: "grid", serveNumber: "all", serveSide: "ad" }).counts.hiddenByFilter, 0);
  assert.throws(() => layoutServes(serves, { display: "grid", serveNumber: "all", serveSide: "all", limit: 0 }), /limit/);
});

function position(id: string, side: "A" | "B", group: string, quality: PositionSample["quality"] = "observed"): PositionSample {
  return { id, side, playerId: `${side}1`, x: 0, y: side === "A" ? -8 : 8, quality, group, label: id, point: null };
}

test("positions: the limit, the pair filter and the groups count every sample once", () => {
  const samples = Array.from({ length: 30 }, (_, i) =>
    position(`p${i}`, i % 2 === 0 ? "A" : "B", ["won", "lost", "unresolved"][i % 3], (["observed", "estimated", "unknown"] as const)[i % 3]),
  );
  const groups = [
    { id: "won", label: "得点" },
    { id: "lost", label: "失点" },
  ];
  for (const sides of ["all", "A"] as const) {
    for (const limit of [4, 2000]) {
      const p = preparePositions(samples, groups, { sides, limit });
      const c = p.counts;
      assert.equal(c.drawn + c.outOfRange + c.hiddenBySide + c.outsideGroups + c.overGroupLimit + c.overLimit, samples.length, `${sides} ${limit}`);
      assert.equal(p.panels.flatMap((x) => x.samples).length, c.drawn);
      assert.ok(c.drawn <= limit);
      for (const panel of p.panels) for (const s of panel.samples) assert.ok(s.group === panel.group.id && (sides === "all" || s.side === sides));
    }
  }
  assert.equal(preparePositions(samples, groups, { sides: "all", limit: 4 }).counts.overLimit, 20 - 4);
  assert.throws(() => preparePositions([...samples, samples[0]], groups, { sides: "all" }), /Duplicate/);
  assert.throws(() => preparePositions(samples, [...groups, groups[0]], { sides: "all" }), /unique/);
  assert.throws(() => preparePositions(samples, groups, { sides: "all", limit: MAX_POSITION_LIMIT + 1 }), /limit/);
  // A position that does not say whether it was observed is its own state, not dropped.
  assert.deepEqual(countByQuality(samples), { observed: 10, estimated: 10, unknown: 10 });
});

test("positions: the compared groups are capped, so every panel keeps a positive width on a phone", () => {
  const groups = Array.from({ length: 60 }, (_, i) => ({ id: `g${i}`, label: `組${i}` }));
  const samples = Array.from({ length: 120 }, (_, i) => position(`p${i}`, i % 2 === 0 ? "A" : "B", `g${i % 60}`));
  for (const list of [[], samples]) {
    const p = preparePositions(list, groups, { sides: "all" });
    assert.equal(p.panels.length, MAX_POSITION_GROUPS);
    assert.deepEqual(p.panels.map((x) => x.group.id), ["g0", "g1", "g2", "g3"]);
    assert.equal(p.hiddenGroups.length, 60 - MAX_POSITION_GROUPS);
    const c = p.counts;
    assert.equal(c.drawn + c.outOfRange + c.hiddenBySide + c.outsideGroups + c.overGroupLimit + c.overLimit, list.length);
    assert.equal(c.overGroupLimit, list.length === 0 ? 0 : (60 - MAX_POSITION_GROUPS) * 2);
    // The view lays the panels out in one row (the review measured 342 px).
    const layout = { cols: p.panels.length, rows: 1, gapPx: 6 };
    for (let i = 0; i < p.panels.length; i++) assert.ok(panelRect(layout, 342, 400, i).w >= 60, `panel ${i}`);
  }
});

test("the 2D density cells use the shared maximum and the 3D floor", () => {
  const g = densityGrid([{ x: 1, y: -6 }], STAGE_GROUND, { cellM: 0.25, bandwidthM: 0.8 });
  const own = densityCells(g, g.max);
  assert.ok(own.length > 0);
  assert.ok(Math.abs(Math.max(...own.map((c) => c.v)) - 1) < 1e-9, "the peak of the panel with the shared maximum is full");
  assert.ok(own.every((c) => c.v >= DENSITY_FLOOR && c.v <= 1));
  const shared = densityCells(g, g.max * 4);
  assert.ok(Math.max(...shared.map((c) => c.v)) <= 0.25 + 1e-9, "a panel scaled by a larger shared maximum stays lighter");
  assert.ok(shared.length < own.length, "cells below the floor are left out");
  assert.deepEqual(densityCells(densityGrid([], STAGE_GROUND), 0), []);
});

test("density integrates to one, peaks at the sample and is empty without samples", () => {
  const cellM = 0.25;
  const g = densityGrid([{ x: 1, y: -6 }], STAGE_GROUND, { cellM, bandwidthM: 0.8 });
  const total = g.values.reduce((s, v) => s + v, 0) * cellM * cellM;
  assert.ok(Math.abs(total - 1) < 0.02, `integral ${total}`);
  const peak = g.values.indexOf(g.max);
  const px = g.x0 + (peak % g.cols) * cellM;
  const py = g.y0 + Math.floor(peak / g.cols) * cellM;
  assert.ok(Math.hypot(px - 1, py + 6) <= cellM);
  // Two samples share the mass: each kernel integrates to 1/n.
  const two = densityGrid([{ x: 1, y: -6 }, { x: -2, y: 5 }], STAGE_GROUND, { cellM, bandwidthM: 0.8 });
  assert.ok(Math.abs(two.max - g.max / 2) < 1e-6);
  const empty = densityGrid([], STAGE_GROUND);
  assert.equal(empty.samples, 0);
  assert.equal(empty.max, 0);
  assert.throws(() => densityGrid([{ x: NaN, y: 0 }], STAGE_GROUND), /finite/);
  // A position off the grid's ground is a caller error, not a sample silently left out.
  assert.throws(() => densityGrid([{ x: 0, y: -18 }], STAGE_GROUND), /off the ground/);
});

// The body joints and bones of `SMPLH_BODY_JOINT_NAMES` / `SMPLH_SKELETON` in src/utils/schema/player.py.
const PY_SMPLH_SKELETON: [number, number][] = [
  [0, 3], [3, 6], [6, 9], [9, 12], [12, 15],
  [0, 1], [1, 4], [4, 7], [7, 10], [9, 13], [13, 16], [16, 18], [18, 20],
  [0, 2], [2, 5], [5, 8], [8, 11], [9, 14], [14, 17], [17, 19], [19, 21],
];

test("skeleton definitions: SMPL matches the Python body schema, COCO17 draws the body without face bones", () => {
  assert.equal(SMPL_JOINTS.length, 24);
  assert.equal(SMPL_PARENTS.length, 24);
  SMPL_PARENTS.forEach((p, i) => assert.ok(i === 0 ? p === -1 : p >= 0 && p < i));
  const key = (pairs: readonly (readonly [number, number])[]) => pairs.map(([a, b]) => `${a}-${b}`).sort();
  // The neck-to-head bone is drawn as the head sphere instead.
  const head = jointIndex("smpl22", "head");
  assert.deepEqual(key(SKELETONS.smpl22.bones), key(PY_SMPLH_SKELETON.filter(([, b]) => b !== head)));
  assert.equal(SKELETONS.smpl24.bones.length, 22);
  assert.equal(jointIndex("smpl24", "right_wrist"), 21);
  assert.equal(jointIndex("smpl24", "left_collar"), 13);

  const coco = SKELETONS.coco17;
  assert.equal(coco.joints.length, 17);
  assert.deepEqual([...coco.joints], [...COCO17_JOINTS]);
  assert.equal(coco.bones.length, 12);
  for (const [a, b] of coco.bones) for (const j of [a, b]) assert.ok(!coco.head.includes(j), `face joint ${coco.joints[j]} in a bone`);
  assert.deepEqual(coco.head, [0, 1, 2, 3, 4]);
  assert.deepEqual(coco.hips, [jointIndex("coco17", "left_hip"), jointIndex("coco17", "right_hip")]);
  assert.throws(() => jointIndex("coco17", "pelvis"), /Unknown joint/);
});

function seq(
  frames: PoseSequence["frames"],
  ball: PoseSequence["ball"] = null,
  extra: Partial<Pick<PoseSequence, "skeleton" | "contactWindow" | "side" | "id" | "fps">> = {},
): PoseSequence {
  return { id: "s", label: "s", side: "A", color: "#000", skeleton: "smpl22", fps: 10, frames, contactWindow: null, qualityNotes: [], ball, point: null, ...extra };
}

test("pose sampling interpolates, keeps missing joints missing and never bridges a missing frame", () => {
  const j = (z: number): CourtVec3[] => Array.from({ length: 22 }, () => [0, 0, z] as const);
  const missing = j(1).map((p, i) => (i === 5 ? null : p));
  const lost = j(0).map(() => null);
  // 20 fps; the third frame observed nothing, and stays in the list as nulls.
  const s = seq(
    [
      { t: 0, joints: j(0) },
      { t: 0.05, joints: missing },
      { t: 0.1, joints: lost },
      { t: 0.15, joints: j(2) },
    ],
    [[0, 0, 1], [0, 1, 1], null, [0, 3, 1]],
    { fps: 20 },
  );
  assert.equal(poseProblem(s), null);
  const mid = samplePose(s, 0.025);
  assert.ok(mid);
  assert.equal(mid.joints[0]![2], 0.5);
  assert.equal(mid.joints[5], null);
  assert.equal(mid.present, 21);
  for (const t of [0.075, 0.1, 0.125]) assert.equal(samplePose(s, t)?.present, 0, `nothing next to the missing frame at ${t}`);
  assert.equal(samplePose(s, -0.1), null);
  assert.equal(samplePose(s, 0.15)?.present, 22);
  assert.deepEqual(sampleBall(s, 0.025), [0, 0.5, 1]);
  for (const t of [0.075, 0.1, 0.125]) assert.equal(sampleBall(s, t), null, `no ball next to the missing frame at ${t}`);
  assert.deepEqual(sampleBall(s, 0.15), [0, 3, 1]);
  assert.equal(sampleBall(seq(s.frames, null, { fps: 20 }), 0), null, "no ball at all");
});

test("the ball trail breaks at every frame without a ball, however short the gap", () => {
  // 60 fps: the ball is seen in frames 0-6, lost in 7-17, seen in 18-24.
  const fps = 60;
  const t = (i: number) => i / fps;
  const at = (i: number): CourtVec3 => [0, i, 1];
  const frames = Array.from({ length: 25 }, (_, i) => ({ t: t(i), joints: Array.from({ length: 22 }, () => [0, 0, 1] as CourtVec3) }));
  const s = seq(frames, frames.map((_, i) => (i <= 6 || i >= 18 ? at(i) : null)), { fps });
  assert.equal(poseProblem(s), null);
  const after = ballTrail(s, t(24));
  assert.equal(after.length, 2, "two runs, nothing drawn across the gap");
  assert.deepEqual(after[0], [0, 1, 2, 3, 4, 5, 6].map(at));
  assert.deepEqual(after[1], [18, 19, 20, 21, 22, 23, 24].map(at));
  // Inside the gap: the first run only, and no point at the current time (the ball is not known there).
  assert.deepEqual(ballTrail(s, t(12)), [after[0]]);
  assert.deepEqual(ballTrail(s, t(6.5)), [after[0]], "nothing towards the missing frame");
  // Between two frames with a ball, the run ends at the interpolated position.
  const mid = ballTrail(s, t(18.5));
  assert.equal(mid.length, 2);
  assert.deepEqual(mid[1][0], at(18));
  assert.ok(Math.abs(mid[1][1][1] - 18.5) < 1e-9, `${mid[1][1]}`);
  // The first frame after the gap is one point: kept, for the caller to draw as a dot.
  assert.deepEqual(ballTrail(s, t(18)), [after[0], [at(18)]]);
  // A time a hair before the frame (rounding) is that frame: its ball is part of the trail.
  assert.deepEqual(ballTrail(s, t(18) - 1e-6), [after[0], [at(18)]]);
  assert.deepEqual(sampleBall(s, t(18) - 1e-6), at(18));
  assert.deepEqual(ballTrail(seq([]), 1), []);

  // The review's case: one missing frame (1/60 s) between two frames with a ball.
  const short = seq(frames.slice(0, 3), [at(0), null, at(2)], { fps });
  assert.equal(poseProblem(short), null);
  for (const time of [t(0.5), t(1), t(1.5)]) assert.equal(sampleBall(short, time), null, `no ball at ${time * fps} frames`);
  assert.deepEqual(sampleBall(short, t(2)), at(2));
  assert.deepEqual(ballTrail(short, t(2)), [[at(0)], [at(2)]], "two dots, no line across the missing frame");
});

/** COCO17 frames at `fps` from frame 0, times rounded to `decimals`; `joints(i)` gives frame i's joints. */
function cocoFrames(n: number, fps: number, decimals: number, joints: (i: number) => (CourtVec3 | null)[]): PoseSequence["frames"] {
  return Array.from({ length: n }, (_, i) => ({ t: Number((i / fps).toFixed(decimals)), joints: joints(i) }));
}

test("the review's case: a joint seen in one frame between missing ones is drawn at that frame's step, and nowhere else", () => {
  // 60 fps, times rounded to 6 decimals; the right wrist is valid only in frame 1 (0.016667 s), the hips in every frame.
  const wrist = jointIndex("coco17", "right_wrist");
  const hips = SKELETONS.coco17.hips as readonly number[];
  const frames = cocoFrames(4, 60, 6, (i) =>
    COCO17_JOINTS.map((_, k): CourtVec3 | null => (hips.includes(k) || (i === 1 && k === wrist) ? [k * 0.1, -10, 1] : null)),
  );
  const s = seq(frames, null, { skeleton: "coco17", fps: 60 });
  assert.equal(poseProblem(s), null);
  assert.equal(frames[1].t, 0.016667);
  // The slider's steps are the frames themselves, and each step draws exactly its frame.
  const timeline = poseTimeline([s]);
  assert.deepEqual(timeline, frames.map((f) => f.t));
  timeline.forEach((t, i) => assert.deepEqual(samplePose(s, t)?.joints, frames[i].joints, `step ${i}`));
  assert.ok(samplePose(s, timeline[1])!.joints[wrist], "the wrist at its own frame");
  for (const i of [0, 2]) assert.equal(samplePose(s, timeline[i])!.joints[wrist], null, `no wrist at frame ${i}`);
  // Steps of 1/60 s from 0, as the old slider made them, miss the rounded time; the frame is still read as that frame.
  const evenStep = 1 * (1 / 60);
  assert.notEqual(evenStep, frames[1].t);
  assert.deepEqual(framePosition(s, evenStep), { a: 1, b: 1, w: 0 });
  assert.ok(samplePose(s, evenStep)!.joints[wrist]);
  // Between frames (e.g. while another sequence is on its own frame) the wrist is not made up next to a missing one.
  assert.equal(samplePose(s, 0.025)!.joints[wrist], null);
});

test("the frame at a time: within a quarter frame it is that frame, else the two around it", () => {
  const frames = cocoFrames(5, 30, 3, () => COCO17_JOINTS.map((): CourtVec3 => [0, -10, 1]));
  const s = seq(frames, null, { skeleton: "coco17", fps: 30 });
  const q = FRAME_TIME_TOLERANCE / 30;
  assert.deepEqual(framePosition(s, 0.033), { a: 1, b: 1, w: 0 });
  assert.deepEqual(framePosition(s, 0.033 + q * 0.99), { a: 1, b: 1, w: 0 });
  assert.deepEqual(framePosition(s, 0.033 - q * 0.99), { a: 1, b: 1, w: 0 });
  const mid = framePosition(s, 0.05);
  assert.equal(mid?.a, 1);
  assert.equal(mid?.b, 2);
  assert.ok(Math.abs(mid!.w - 0.5) < 0.05);
  // At the ends: within the tolerance it is the end frame, beyond it nothing.
  assert.deepEqual(framePosition(s, -q * 0.99), { a: 0, b: 0, w: 0 });
  assert.deepEqual(framePosition(s, 0.133 + q * 0.99), { a: 4, b: 4, w: 0 });
  assert.equal(framePosition(s, -q * 1.01), null);
  assert.equal(framePosition(s, 0.133 + q * 1.01), null);
});

test("several sequences share one slider: each step is a frame of one, and the others read it as their own frame when they have one", () => {
  const body = () => COCO17_JOINTS.map((): CourtVec3 => [0, -10, 1]);
  // The same 30 fps grid rounded two ways, a 60 fps sequence, and one half a frame off the grid.
  const a = seq(cocoFrames(10, 30, 3, body), null, { id: "a", skeleton: "coco17", fps: 30 });
  const b = seq(cocoFrames(10, 30, 6, body), null, { id: "b", skeleton: "coco17", fps: 30 });
  const c = seq(cocoFrames(20, 60, 6, body), null, { id: "c", skeleton: "coco17", fps: 60 });
  const d = seq(
    cocoFrames(10, 30, 6, body).map((f) => ({ ...f, t: f.t + 1 / 60 })),
    null,
    { id: "d", skeleton: "coco17", fps: 30 },
  );
  const timeline = poseTimeline([a, b, c, d]);
  // c's 20 frames cover a's and b's; d's frames fall on c's odd frames, and its last frame is a step of its own.
  assert.equal(timeline.length, 20);
  for (const s of [a, b, c, d])
    for (const f of s.frames) {
      const step = nearestStep(timeline, f.t);
      assert.deepEqual(framePosition(s, timeline[step]), { a: s.frames.indexOf(f), b: s.frames.indexOf(f), w: 0 }, `${s.id} t=${f.t}`);
    }
  // Playback holds each step until the next one, and the last for one frame of the finest sequence (60 fps).
  const durations = stepDurations(timeline, [a, b, c, d]);
  timeline.slice(0, -1).forEach((t, i) => assert.ok(Math.abs(durations[i] - (timeline[i + 1] - t)) < 1e-12, `step ${i}`));
  assert.equal(durations[durations.length - 1], 1 / 60);
  assert.deepEqual(poseTimeline([]), []);
  assert.deepEqual(stepDurations([], []), []);
});

test("pose problems are detected", () => {
  const j = (n: number): CourtVec3[] => Array.from({ length: n }, () => [0, 0, 1] as const);
  assert.equal(poseProblem(seq([])), "no_frames");
  assert.equal(poseProblem(seq([{ t: 0, joints: j(17) }])), "joint_count");
  assert.equal(poseProblem(seq([{ t: 0, joints: j(22) }, { t: 0.1, joints: j(24) }])), "joint_count");
  assert.equal(poseProblem(seq([{ t: 0.1, joints: j(22) }, { t: 0.1, joints: j(22) }])), "frame_step");
  // A skipped frame must be in the list (as nulls), not left out: at 10 fps, 0.2 s is two frames.
  assert.equal(poseProblem(seq([{ t: 0, joints: j(22) }, { t: 0.2, joints: j(22) }])), "frame_step");
  assert.equal(poseProblem(seq([{ t: 0, joints: j(22) }, { t: 0.1, joints: j(22) }])), null);
  // Timestamps rounded to the millisecond still make a step of one frame.
  assert.equal(poseProblem(seq([0, 0.033, 0.067, 0.1].map((t) => ({ t, joints: j(22) })), null, { fps: 30 })), null);
  assert.equal(poseProblem(seq([{ t: 0, joints: j(22) }], null, { fps: 0 })), "bad_fps");
  assert.equal(poseProblem(seq([{ t: 0, joints: j(22) }], null, { fps: NaN })), "bad_fps");
  assert.equal(poseProblem(seq([{ t: 0, joints: [[0, NaN, 0], ...j(21)] }])), "non_finite");
  assert.equal(poseProblem(seq([{ t: 0, joints: j(22) }])), null);
  assert.equal(poseProblem(seq([{ t: 0, joints: j(24) }], null, { skeleton: "smpl24" })), null);
  assert.equal(poseProblem(seq([{ t: 0, joints: j(17) }], null, { skeleton: "coco17" })), null);
  const many = Array.from({ length: MAX_POSE_FRAMES + 1 }, (_, i) => ({ t: i / 30, joints: j(22) }));
  assert.equal(poseProblem(seq(many, null, { fps: 30 })), "too_many_frames");
  assert.equal(poseProblem(seq(many.slice(0, MAX_POSE_FRAMES), null, { fps: 30 })), null);
  assert.equal(poseProblem(seq([{ t: 0, joints: j(22) }], null, { contactWindow: { start: 0.1, end: 0 } })), "bad_contact_window");
  const two = [
    { t: 0, joints: j(22) },
    { t: 0.1, joints: j(22) },
  ];
  assert.equal(poseProblem(seq(two, [[0, 0, 1]])), "ball_frame_count", "one ball per frame");
  assert.equal(poseProblem(seq(two, [[0, 0, 1], [0, Infinity, 1]])), "non_finite");
  assert.equal(poseProblem(seq(two, [null, [0, 1, 1]])), null);
  const noHips = j(22).map((p, i) => (i === 1 || i === 2 ? null : p));
  assert.equal(poseProblem(seq([{ t: 0, joints: noHips }])), "no_hips");
});

/** A standing COCO17 figure whose hips are at (x, y), facing +y for pair A and -y for pair B. */
function standing(id: string, side: "A" | "B", x: number, y: number, skeleton: SkeletonKind = "coco17"): PoseSequence {
  const f = side === "A" ? 1 : -1;
  const frames = [-0.1, 0, 0.1].map((t) => ({
    t,
    joints: SKELETONS[skeleton].joints.map((name): CourtVec3 => {
      const lr = name.startsWith("left_") ? -f : name.startsWith("right_") ? f : 0;
      const z = /ankle|foot/.test(name) ? 0.05 : /knee/.test(name) ? 0.5 : /hip|pelvis/.test(name) ? 0.95 : 1.5;
      return [x + lr * 0.2 + t, y + (name.includes("wrist") ? f * 0.4 : 0), z];
    }),
  }));
  return seq(frames, null, { id, side, skeleton });
}

/** Triangulated ankles 0.4 m below the ground: valid (within `COURT_LIMIT_M.belowGround`) and drawn where they are. */
function sunk(id: string, side: "A" | "B", x: number, y: number): PoseSequence {
  const s = standing(id, side, x, y);
  const names = SKELETONS[s.skeleton].joints;
  return { ...s, frames: s.frames.map((f) => ({ t: f.t, joints: f.joints.map((j, i): CourtVec3 | null => (j && /ankle/.test(names[i]) ? [j[0], j[1], -0.4] : j)) })) };
}

test("the 2D back view frames every joint of every frame, shared by side-by-side panels", () => {
  const sets: PoseSequence[][] = [
    [smash("smash", "A", 2, -10)],
    [smash("smash", "A", 2, -10), standing("b", "B", -2, 9)],
    labSwings("across_ends"),
    // A foot below the ground is drawn, not cut at the ground line; the panel beside it keeps the same scale.
    [sunk("sunk", "A", 1, -11)],
    [sunk("sunk", "A", 1, -11), smash("smash", "B", -2, 10)],
  ];
  for (const sequences of sets) {
    const frame = backViewFrame(sequences);
    for (const s of sequences) {
      const box = backViewBox([s], s.side, frame);
      assert.ok(box);
      assert.ok(box.width >= frame.widthM && box.height >= frame.heightM, "panels share at least one frame size");
      for (const f of s.frames)
        for (const j of f.joints) {
          if (!j) continue;
          const x = backX(s.side, j);
          const y = -j[2];
          assert.ok(x >= box.minX && x <= box.minX + box.width, `${s.id} x ${x}`);
          assert.ok(y >= box.minY && y <= box.minY + box.height, `${s.id} height ${j[2]} in ${-box.minY}`);
        }
    }
  }
  assert.ok(backViewFrame([smash("smash", "A", 2, -10)]).heightM > 2.6, "taller than the raised wrist");
  assert.ok(backViewFrame([sunk("sunk", "A", 1, -11)]).depthM > 0.4, "deeper than the sunk ankle");
  // The 3D focus spans the same heights (`poseHeightRange`).
  assert.deepEqual(poseHeightRange([sunk("sunk", "A", 1, -11)]), { low: -0.4, high: 1.5 });
  assert.equal(poseFocus([sunk("sunk", "A", 1, -11)]).min[2], -0.4);
  assert.equal(poseFocus([standing("a", "A", 1, -11)]).min[2], 0, "from the ground when every joint is above it");
  // From behind B's end, B's right hand (−x) is on the right.
  assert.equal(backX("B", [-1, 9, 1]), 1);
  // Ghosts: at their own frame the figure is there instead (10 fps: within a quarter frame, 0.025 s).
  const ten = standing("a", "A", 2, -10);
  assert.deepEqual(visibleGhostTimes(ten, [0, 0.5], 0), [0.5]);
  assert.deepEqual(visibleGhostTimes(ten, [0, 0.5], 0.001), [0.5], "a rounded time is the same frame");
  assert.deepEqual(visibleGhostTimes(ten, [0, 0.5], 0.1), [0, 0.5]);
});

test("aligning a sequence moves its hips onto the reference and turns it for the other end", () => {
  const a = standing("a", "A", 2, -10);
  const b = standing("b", "B", -1, 9);
  assert.deepEqual(anchorOf(a), [2, -10, 0]);
  const moved = alignTo(b, a);
  assert.deepEqual(anchorOf(moved), [2, -10, 0]);
  // Turned half a circle: B's right hand now points the same way as A's (right of a player facing +y is +x).
  const rw = jointIndex("coco17", "right_wrist");
  const frameAt0 = (s: PoseSequence) => s.frames.find((fr) => fr.t === 0)!;
  const ra = frameAt0(a).joints[rw]!;
  const rb = frameAt0(moved).joints[rw]!;
  assert.ok(Math.hypot(ra[0] - rb[0], ra[1] - rb[1], ra[2] - rb[2]) < 1e-9, `${ra} vs ${rb}`);
  assert.deepEqual(alignTo(standing("c", "A", 0, -5), a).frames[1].joints[rw], ra, "same end: moved only");

  const view: PanelView = { from: [2, -10, 0], to: [-1, 9, 0], turn: true };
  assert.deepEqual(panelPoint(view, [2, -10, 1.5]), [-1, 9, 1.5]);
  assert.deepEqual(panelPoint(view, [2, -14, 3]), [-1, 13, 3], "a camera behind A ends up behind B");
  assert.deepEqual(panelPoint({ ...view, turn: false }, [2, -14, 3]), [-1, 5, 3]);
});

/** A smash: the hips stay put while the hitting arm reaches 2.6 m above the ground. */
function smash(id: string, side: "A" | "B", x: number, y: number): PoseSequence {
  const s = standing(id, side, x, y);
  const rw = jointIndex("coco17", "right_wrist");
  const re = jointIndex("coco17", "right_elbow");
  const frames = s.frames.map((f) => ({
    t: f.t,
    joints: f.joints.map((j, i): CourtVec3 | null => {
      const hips = s.frames[1].joints[jointIndex("coco17", "left_hip")]!;
      const base: CourtVec3 = j ? [j[0] - f.t, j[1], j[2]] : hips;
      if (i === rw) return [base[0], base[1], f.t === 0 ? 2.6 : 2.2];
      if (i === re) return [base[0], base[1], 2.05];
      return base;
    }),
  }));
  return { ...s, frames };
}

test("the default pose view keeps every compared player in view, in panels and overlaid", () => {
  const sets: PoseSequence[][] = [
    // A raised arm with still hips must stay in view (the frame follows every joint, not the hips).
    [smash("smash", "A", 2, -10)],
    [smash("smash", "A", 2, -10), standing("b", "B", -2, 9)],
    // The review's case: two players at opposite ends.
    [standing("a", "A", 2, -10), standing("b", "B", 2, 10)],
    [standing("a", "A", 2.2, -10.6), standing("b", "A", -3, -2), standing("c", "B", -1.8, 10.9, "smpl24")],
    labSwings("across_ends"),
    // Feet below the ground stay in view too.
    [sunk("sunk", "A", 1, -11), smash("smash", "B", -2, 10)],
  ];
  for (const sequences of sets) {
    for (const arrangement of ["panels", "overlay"] as const) {
      const layout = poseLayout(sequences, arrangement);
      for (const aspect of [0.35, 0.8, 1.6]) {
        for (const { id } of VIEW_PRESETS) {
          const pose = presetPose(id as ViewPreset, aspect, layout.focus);
          for (const panel of layout.panels) {
            const camera = panel.view
              ? { position: panelPoint(panel.view, pose.position), target: panelPoint(panel.view, pose.target) }
              : pose;
            for (const s of panel.sequences)
              for (const f of s.frames)
                for (const j of f.joints) {
                  if (!j) continue;
                  const q = project(camera, j, aspect);
                  assert.ok(
                    q.depth > 0 && Math.abs(q.x) <= 1 && Math.abs(q.y) <= 1,
                    `${arrangement} ${id} @${aspect} ${s.id} t=${f.t}: NDC ${q.x.toFixed(2)},${q.y.toFixed(2)}`,
                  );
                }
          }
        }
      }
    }
  }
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

test("a focused preset keeps the focus box in view: a subject, or the court widened to what is drawn", () => {
  const subject: ViewFocus = { kind: "subject", min: [0.8, -11.2, 0], max: [3.2, -8.8, 2.8] };
  // A lob above the court box, a player well behind the baseline and one wide of the court.
  const drawn = courtFocus([
    [0, 2, 9],
    [1, -16.5, 0],
    [8.2, 3, 0],
  ]);
  assert.deepEqual(drawn, { kind: "court", min: [-6.2, -16.5, 0], max: [8.2, 13.2, 9] });
  for (const focus of [subject, drawn])
    for (const aspect of [0.17, 0.5, 1.8])
      for (const { id } of VIEW_PRESETS) {
        const pose = presetPose(id as ViewPreset, aspect, focus);
        for (const x of [focus.min[0], focus.max[0]])
          for (const y of [focus.min[1], focus.max[1]])
            for (const z of [focus.min[2], focus.max[2]]) {
              const q = project(pose, [x, y, z], aspect);
              assert.ok(q.depth > 0 && Math.abs(q.x) <= 1 && Math.abs(q.y) <= 1, `${focus.kind} ${id} @${aspect}`);
            }
      }
  // The court alone keeps its framing (aimed low, near the middle).
  for (const { id } of VIEW_PRESETS) assert.deepEqual(presetPose(id, 1.2, courtFocus([])), presetPose(id, 1.2));
  assert.throws(() => presetPose("side", 1, { kind: "subject", min: [1, 0, 0], max: [0, 1, 1] }), /min <= max/);
  assert.throws(() => courtFocus([[0, NaN, 0]]), /not finite/);
  for (const aspect of [0, -1, NaN]) assert.throws(() => presetPose("top", aspect), /aspect must be positive/);
});

test("the orbit's limits come from the presets: every preset is inside the distance range, and the far plane beyond it", () => {
  const subject: ViewFocus = { kind: "subject", min: [0.8, -11.2, 0], max: [1.4, -10.6, 1.9] };
  const frames = [
    { focus: null, ground: STAGE_GROUND },
    { focus: subject, ground: STAGE_GROUND },
    courtFrame([[0, -18, 10]]),
    courtFrame([[-19, 29, 0]]),
  ];
  for (const { focus, ground } of frames)
    for (const aspect of [0.12, 0.35, 1, 2.6]) {
      const limits = orbitLimits(aspect, focus, ground);
      assert.ok(limits.minDistance <= ORBIT_DISTANCE_M.min && limits.maxDistance >= ORBIT_DISTANCE_M.max);
      for (const { id } of VIEW_PRESETS) {
        const pose = presetPose(id, aspect, focus);
        const d = poseDistance(pose);
        assert.ok(d >= limits.minDistance && d <= limits.maxDistance, `${id} @${aspect}: ${d} outside ${limits.minDistance}..${limits.maxDistance}`);
        assert.deepEqual(clampOrbitTarget(pose.target), pose.target, `${id} @${aspect}: the orbit would move the preset's centre`);
      }
      // The far plane reaches across the drawn ground from the farthest camera.
      assert.ok(limits.far >= limits.maxDistance + Math.hypot(ground.maxX - ground.minX, ground.maxY - ground.minY), `${limits.far}`);
    }
  // A narrow panel's side view needs more than the usual distance: the limit widens to it instead of cutting it short.
  assert.ok(orbitLimits(0.35, null, STAGE_GROUND).maxDistance > 100);
  // A ground smaller than the stage the orbit moves over is a caller error.
  assert.throws(() => orbitLimits(1, null, { ...STAGE_GROUND, maxY: 10 }), /hold the stage/);
});

test("panels split the canvas with gaps and cover it", () => {
  const layout = { cols: 2, rows: 2, gapPx: 6 };
  const a = panelRect(layout, 806, 406, 0);
  const d = panelRect(layout, 806, 406, 3);
  assert.deepEqual(a, { x: 0, y: 0, w: 400, h: 200 });
  assert.deepEqual(d, { x: 406, y: 206, w: 400, h: 200 });
});

test("the benchmark meter ignores the idle time before its first frame", () => {
  const m = new FrameMeter(4000);
  // The page was idle for 5 s before the first frame after the start: not counted.
  assert.deepEqual(m.tick(5000), { stepSec: 0, done: false });
  let t = 5000;
  let done = false;
  let frames = 0;
  while (!done) {
    t += 16;
    const r = m.tick(t);
    assert.ok(Math.abs(r.stepSec - 0.016) < 1e-12);
    done = r.done;
    frames += 1;
  }
  assert.equal(frames, Math.ceil(4000 / 16));
  const summary = m.summary();
  assert.ok(summary);
  assert.equal(summary.frames, frames);
  assert.equal(summary.p50Ms, 16);
  assert.equal(summary.pauses, 0);
  assert.equal(new FrameMeter(4000).summary(), null);
  assert.throws(() => new FrameMeter(0), /positive/);
});

test("the benchmark meter leaves out a stop in the middle (off screen) and says it happened", () => {
  const m = new FrameMeter(4000);
  m.tick(0);
  let t = 0;
  for (let i = 0; i < 10; i++) m.tick((t += 16));
  // Drawing stops for 5 s (the canvas left the screen), then resumes. A frame already on its way
  // when drawing stopped is drawn just after the stop: it must not become the start of an interval.
  m.pause();
  assert.deepEqual(m.tick((t += 4)), { stepSec: 0, done: false });
  t += 5000;
  assert.deepEqual(m.tick(t), { stepSec: 0, done: false }, "nothing counts before resume");
  m.resume();
  t += 30;
  assert.deepEqual(m.tick(t), { stepSec: 0, done: false }, "the stop neither advances the orbit nor ends the run");
  let frames = 10;
  let done = false;
  while (!done) {
    done = m.tick((t += 16)).done;
    frames += 1;
  }
  const summary = m.summary();
  assert.ok(summary);
  assert.equal(summary.frames, frames);
  assert.equal(frames, Math.ceil(4000 / 16));
  assert.ok(Math.abs(summary.fps - 62.5) < 1e-6, `fps ${summary.fps}`);
  assert.equal(summary.maxMs, 16);
  assert.equal(summary.pauses, 1);
  // A stop before the first frame is the ordinary idle wait, not a pause.
  const idle = new FrameMeter(1000);
  idle.pause();
  idle.resume();
  idle.tick(100);
  idle.tick(116);
  assert.equal(idle.summary()?.pauses, 0);
  assert.equal(idle.summary()?.frames, 1);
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
  assert.deepEqual(
    bounceFromLanding({ x: 1, y: 2, source: "estimated", call: "out", practicalCall: "out", practicalSources: ["estimated_landing"] }),
    { x: 1, y: 2, call: "out", source: "estimated" },
  );

  assert.equal(courtSide("A"), "A");
  assert.equal(courtSide("B"), "B");
  assert.deepEqual(sideLabelsOf([{ id: "B", label: "後" }, { id: "A", label: "前" }]), { A: "前", B: "後" }, "by id, not by order");
  assert.throws(() => sideLabelsOf([{ id: "A", label: "x" }, { id: "A", label: "y" }]), /pairs A and B/);
  assert.equal(positionQuality(true), "observed");
  assert.equal(positionQuality(false), "estimated");
  assert.equal(positionQuality(null), "unknown");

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
  // The lab shows the landings #3590 can return: an observed position without a call, and isolated samples.
  assert.ok(all.some((i) => i.bounce?.source === "observed" && i.bounce.call === "unknown"));
  assert.ok(trajectories.A.items.slice(0, 100).some((i) => isolatedPoints(i) > 0));
  // Pair A hits from its own end towards pair B.
  for (const i of trajectories.A.items) assert.ok(i.segments[0][0][2] < 1.5, i.id);

  const serves = labServes();
  for (const serve of [...serves.A, ...serves.B]) {
    if (serve.trajectoryMissingReason) assert.equal(serve.segments.length, 0);
    else assert.equal(trajectoryProblem(serveToTrajectory(serve)), null, serve.id);
    assert.ok(serve.point && points.has(serve.point.pointId), serve.id);
  }
  assert.ok([...serves.A, ...serves.B].some((serve) => serve.trajectoryMissingReason));
  // Pair A faces +y, so its right (deuce) half is x > 0 and the serve goes across.
  for (const s of serves.A.filter((s) => !s.trajectoryMissingReason && s.serveSide === "deuce" && s.bounce?.call === "in")) {
    const start = s.segments[0][0];
    assert.ok(start[1] > 0 && start[2] < -COURT.halfLength, s.id);
    assert.ok(s.bounce!.x < 0 && s.bounce!.y > 0 && s.bounce!.y < COURT.serviceLineFromNet, s.id);
  }

  const positions = labPositions();
  assert.ok(positions.samples.some((p) => p.quality === "estimated"));
  assert.ok(positions.samples.some((p) => p.quality === "unknown"));
  for (const p of positions.samples) assert.ok(p.side === "A" ? p.y < 0 : p.y > 0, p.id);
  // Missing positions are kept per phase, so a view shows the count of the phase it draws.
  const missingIn = (phase: (typeof POSITION_PHASES)[number]["id"]) => positions.missing[phase].reduce((s, m) => s + m.count, 0);
  const perPhase = POSITION_PHASES.map((p) => missingIn(p.id));
  assert.ok(perPhase.every((n) => n > 0));
  assert.ok(new Set(perPhase).size > 1, `phases differ: ${perPhase}`);
  const players = labMatch().sides.reduce((s, side) => s + side.players.length, 0);
  for (const phase of POSITION_PHASES) {
    const drawn = positions.samples.filter((p) => p.phase === phase.id).length;
    assert.equal(drawn + missingIn(phase.id), labMatch().points.length * players, phase.id);
  }

  for (const swing of [...labSwings("same_spot"), ...labSwings("across_ends")]) {
    assert.equal(poseProblem(swing), null, swing.id);
    // Rigid segments: the thigh keeps its length through the swing.
    const hip = jointIndex(swing.skeleton, "right_hip");
    const knee = jointIndex(swing.skeleton, "right_knee");
    const lengths = swing.frames.map((f) => {
      const a = f.joints[hip]!;
      const b = f.joints[knee]!;
      return Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
    });
    assert.ok(Math.max(...lengths) - Math.min(...lengths) < 0.01, `${swing.id} thigh ${Math.min(...lengths)}..${Math.max(...lengths)}`);
    for (const f of swing.frames) for (const j of f.joints) if (j) assert.ok(j[2] > -0.01, "no joint below the ground");
  }
  const [success, late] = labSwings("same_spot");
  assert.equal(success.skeleton, "coco17");
  assert.ok(success.contactWindow && success.contactWindow.start <= 0 && success.contactWindow.end >= 0);
  const lw = jointIndex("coco17", "left_wrist");
  assert.ok(late.frames.some((f) => f.joints[lw] === null), "the late swing has occluded joints");
  assert.ok(late.qualityNotes.length > 0, "and says why");
  assert.equal(ballTrail(late, 0.3).length, 2, "its ball track drops out for a while");
  const across = labSwings("across_ends");
  assert.deepEqual(across.map((s) => s.side), ["A", "A", "B"]);
  // One swing at 60 fps: lost frames around a frame with only the right wrist, and no ball there.
  const [lone] = labSwings("lone_frame");
  assert.equal(poseProblem(lone), null);
  assert.equal(lone.fps, LONE_FRAME.fps);
  assert.equal(lone.frames[LONE_FRAME.contactFrame].t, 0);
  for (const i of LONE_FRAME.lost) assert.ok(lone.frames[i].joints.every((j) => j === null) && lone.ball![i] === null, `frame ${i} is lost`);
  const kept = lone.frames[LONE_FRAME.lone].joints.flatMap((j, k) => (j ? [k] : []));
  assert.deepEqual(kept, [jointIndex("coco17", LONE_FRAME.joint)]);
  assert.equal(lone.ball![LONE_FRAME.lone], null);
  for (const i of [LONE_FRAME.lost[0] - 1, LONE_FRAME.lost[1] + 1]) assert.equal(samplePose(lone, lone.frames[i].t)?.present, 17, `frame ${i} is whole`);
  assert.deepEqual(poseTimeline([lone]), lone.frames.map((f) => f.t));
  assert.equal(across[2].skeleton, "smpl24");
  // The same swing as COCO17 and as SMPL stands at the same place.
  const spec = { id: "x", label: "x", side: "A", color: "#000", at: { x: 1, y: -9 }, lateSec: 0, kneeLoad: 0.5, miss: false, point: null, contactWindow: null } as const;
  const coco = anchorOf(syntheticSwing({ ...spec, skeleton: "coco17" }))!;
  const smpl = anchorOf(syntheticSwing({ ...spec, skeleton: "smpl24" }))!;
  assert.ok(Math.hypot(coco[0] - smpl[0], coco[1] - smpl[1]) < 0.05, `${coco} vs ${smpl}`);
});

/** Consecutive equal values: `[0, 0, 1]` → `[{ value: 0, length: 2 }, { value: 1, length: 1 }]`. */
function runsOf(values: readonly number[]): { value: number; length: number }[] {
  const runs: { value: number; length: number }[] = [];
  for (const value of values) {
    const last = runs[runs.length - 1];
    if (last && last.value === value) last.length += 1;
    else runs.push({ value, length: 1 });
  }
  return runs;
}

test("the review's case: playback shows both frames of a 60 fps pair at every speed, the last as long as the first, across the loop", () => {
  // Frames at 0 and 0.016667 s; the right wrist is valid only in the last one, the hips in both.
  const wrist = jointIndex("coco17", "right_wrist");
  const hips = SKELETONS.coco17.hips as readonly number[];
  const frames = cocoFrames(2, 60, 6, (i) =>
    COCO17_JOINTS.map((_, k): CourtVec3 | null => (hips.includes(k) || (i === 1 && k === wrist) ? [k * 0.1, -10, 1] : null)),
  );
  const s = seq(frames, null, { skeleton: "coco17", fps: 60 });
  assert.equal(poseProblem(s), null);
  const timeline = poseTimeline([s]);
  assert.deepEqual(timeline, [0, 0.016667]);
  const durations = stepDurations(timeline, [s]);
  for (const speed of PLAYBACK_SPEEDS) {
    // A fixed clock: draws at 60 Hz for six loops of the pair.
    const perFrame = 1 / speed;
    const clock = playbackClock(durations, 0, speed);
    const shown = Array.from({ length: 12 * perFrame }, (_, i) => clock(5000 + (i * 1000) / 60));
    const runs = runsOf(shown);
    // Frame 0, frame 1, frame 0 again, ...: the last frame is shown before the loop returns to the first.
    assert.ok(runs.length >= 11, `${speed}x: ${shown.join("")}`);
    runs.forEach((run, i) => assert.equal(run.value, i % 2, `${speed}x: ${shown.join("")}`));
    // Each frame is held for its time (1/60 s of data at this speed), the last as long as the first; the final run is cut by the end of the test.
    for (const run of runs.slice(0, -1)) assert.ok(Math.abs(run.length - perFrame) <= 1, `${speed}x: ${shown.join("")}`);
    // The wrist is drawn exactly when the last frame is shown.
    for (const step of shown) assert.equal(samplePose(s, timeline[step])?.joints[wrist] != null, step === 1);
  }
});

test("playback moves at most one frame per draw: slow draws slow it down rather than skip, fast draws hold each frame its time", () => {
  const durations = [0.125, 0.125, 0.125];
  // Draws every 250 ms at 1x (two frames' time each): every frame is still shown, in order, without a backlog.
  const slow = playbackClock(durations, 0, 1);
  assert.deepEqual([0, 250, 500, 750, 1000, 1250, 1500].map(slow), [0, 1, 2, 0, 1, 2, 0]);
  // Draws every 31.25 ms: four draws per frame, from the step playback started on.
  const fast = playbackClock(durations, 1, 1);
  assert.deepEqual(
    Array.from({ length: 13 }, (_, i) => fast(i * 31.25)),
    [1, 1, 1, 1, 2, 2, 2, 2, 0, 0, 0, 0, 1],
  );
  // Half speed: eight draws per frame.
  const half = playbackClock(durations, 0, 0.5);
  assert.deepEqual(runsOf(Array.from({ length: 24 }, (_, i) => half(i * 31.25))).map((r) => r.length), [8, 8, 8]);
  assert.deepEqual(advancePlayback(durations, { step: 2, heldSec: 0.0625 }, 0.09375), { step: 0, heldSec: 0 });
  // The review's case: a 150 ms stall before advancing to the last frame at 1/4 speed must not cut the last frame short.
  const pairDurations = [1 / 60, 1 / 60];
  const stalled = playbackClock(pairDurations, 0, 0.25);
  assert.equal(stalled(0), 0);
  assert.equal(stalled(50), 0);
  // 150 ms stall advances to frame 1 (last frame), which must then hold for its full ~66.7 ms instead of wrapping at 216.667 ms.
  assert.equal(stalled(200), 1);
  assert.equal(stalled(216.667), 1);
  assert.equal(stalled(233.333), 1);
  assert.equal(stalled(250), 1);
  assert.equal(stalled(266.667), 0);
  for (const speed of [0, -1, NaN]) assert.throws(() => playbackClock(durations, 0, speed), /positive/);
  const back = playbackClock(durations, 0, 1);
  back(100);
  assert.throws(() => back(50), /go back/);
  assert.throws(() => advancePlayback(durations, { step: 3, heldSec: 0 }, 0), /not on the timeline/);
  assert.throws(() => advancePlayback(durations, { step: 0, heldSec: 0 }, -0.01), /cannot move/);
});

test("the court frame is the stage widened to every valid point, with the 3D focus from the same points; no play reaches beyond the limit", () => {
  assert.deepEqual(courtFrame([]), { ground: STAGE_GROUND, focus: courtFocus([]) });
  const points: CourtVec3[] = [
    [0, -18, 0],
    [9, 4, 2],
  ];
  const f = courtFrame(points);
  assert.deepEqual(f.ground, { minX: STAGE_GROUND.minX, maxX: 10, minY: -19, maxY: STAGE_GROUND.maxY });
  assert.deepEqual(f.focus, courtFocus(points));
  const L = COURT_LIMIT_M;
  const beyond: CourtVec3[] = [
    [0, -(L.halfLength + 0.1), 0],
    [L.halfWidth + 0.1, 0, 0],
    [0, 0, L.height + 0.1],
    [0, 0, -L.belowGround - 0.1],
    [0, NaN, 0],
  ];
  for (const p of beyond) assert.throws(() => courtFrame([p]), /out of range/, `${p}`);
  // Points the display moved itself (the overlay's aligned figures) widen the ground without the limit.
  assert.equal(groundAround([[0, -40, 0]]).minY, -41);
  assert.throws(() => groundAround([[0, NaN, 0]]), /not finite/);
});

test("the review's case: a position behind the stage is drawn and on the density; one no play reaches is counted out of range", () => {
  const groups = [{ id: "won", label: "得点" }];
  const deep = { ...position("deep", "A", "won"), y: -18 };
  const far = { ...position("far", "A", "won"), y: -40 };
  const samples = [deep, far, position("near", "B", "won")];
  const p = preparePositions(samples, groups, { sides: "all" });
  assert.equal(p.counts.outOfRange, 1);
  assert.equal(p.counts.drawn, 2);
  assert.deepEqual(p.panels[0].samples.map((s) => s.id), ["deep", "near"]);
  // The frame holds the deep position, and the far one does not widen it.
  const frame = positionFrame(samples);
  assert.equal(frame.ground.minY, -19);
  assert.equal(frame.focus.min[1], -18);
  // The density of pair A is the deep position, over the shared ground: its peak is there, and only the tail beyond the ground's edge is cut.
  const [a, b] = densityBySide(p.panels[0].samples, "all", frame.ground);
  assert.equal(a.grid.samples, 1);
  assert.equal(b.grid.samples, 1);
  const peak = a.grid.values.indexOf(a.grid.max);
  const px = a.grid.x0 + (peak % a.grid.cols) * a.grid.cellM;
  const py = a.grid.y0 + Math.floor(peak / a.grid.cols) * a.grid.cellM;
  assert.ok(Math.hypot(px - deep.x, py - deep.y) <= a.grid.cellM, `peak at ${px}, ${py}`);
  const mass = a.grid.values.reduce((sum, v) => sum + v, 0) * a.grid.cellM ** 2;
  assert.ok(mass > 0.85 && mass < 1, `${mass}`);
  assert.ok(densityCells(a.grid, a.grid.max).some((c) => c.y < -STAGE_GROUND.maxY), "cells beyond the old stage are drawn");
  // The ground is not a whole number of cells wide: the last cells are cut at its edge, never drawn past it.
  const g = frame.ground;
  assert.notEqual((g.maxX - g.minX) % a.grid.cellM, 0);
  const wide = densityGrid([{ x: g.maxX - 0.05, y: g.maxY - 0.05 }], g);
  assert.deepEqual(wide.ground, g);
  const cut = densityCells(wide, wide.max);
  for (const c of cut) assert.ok(c.area.minX >= g.minX && c.area.maxX <= g.maxX && c.area.minY >= g.minY && c.area.maxY <= g.maxY, JSON.stringify(c.area));
  assert.ok(cut.some((c) => c.area.maxX === g.maxX && c.area.maxX - c.area.minX < wide.cellM), "the last column is cut");
});

test("the review's case: a lob landing beyond the stage widens the frame; a trajectory no play reaches is out of range", () => {
  const lob: TrajectoryItem = {
    ...item("lob", [
      [
        [0, 0, -10, 1],
        [0.6, 0, 4, 9],
        [1.2, 0, 17, 0.5],
      ],
    ]),
    bounce: { x: 0, y: 18, call: "out", source: "observed" },
  };
  const wild = item("wild", [
    [
      [0, 0, -10, 1],
      [0.5, 0, 40, 3],
    ],
  ]);
  const wildBounce: TrajectoryItem = { ...item("wild-bounce", [arc]), bounce: { x: 0, y: 31, call: "out", source: "estimated" } };
  assert.equal(trajectoryProblem(lob), null);
  assert.equal(trajectoryProblem(wild), "out_of_range");
  assert.equal(trajectoryProblem(wildBounce), "out_of_range");
  assert.equal(trajectoryProblem({ ...lob, bounce: { x: 0, y: NaN, call: "out", source: "observed" } }), "non_finite");
  const prepared = prepareTrajectories([lob, wild, wildBounce], CATS);
  assert.deepEqual(prepared.drawn.map((i) => i.id), ["lob"]);
  assert.deepEqual(problemCounts(prepared.invalid), [{ reason: "範囲外（コートから遠すぎる点がある）", count: 2 }]);
  const frame = trajectoryFrame([lob, wild, wildBounce]);
  assert.equal(frame.ground.maxY, 19);
  assert.equal(frame.focus.max[1], 18);
  assert.equal(frame.focus.max[2], 9);
  assert.deepEqual(trajectoryFrame([wild, wildBounce]), courtFrame([]));
});

test("poses: a joint no play reaches is out of range, and the layout's ground holds every joint drawn, where it is drawn", () => {
  const deep = standing("deep", "A", 0, -18);
  const other = standing("other", "B", 3, 12);
  assert.equal(poseProblem(deep), null);
  assert.equal(poseProblem(standing("far", "A", 0, -40)), "out_of_range");
  assert.equal(poseProblem({ ...deep, ball: deep.frames.map((): CourtVec3 => [0, 0, 40]) }), "out_of_range");
  const panels = poseLayout([deep, other], "panels");
  assert.ok(panels.ground.minY <= -19 + 1e-9 && panels.ground.maxY === STAGE_GROUND.maxY);
  // Overlaid, the other figure is moved onto the deep one: the ground follows the drawn figures.
  const overlay = poseLayout([deep, other], "overlay");
  assert.ok(overlay.ground.minY <= -19 + 1e-9);
  for (const s of overlay.panels[0].sequences)
    for (const f of s.frames) for (const j of f.joints) if (j) assert.ok(j[1] >= overlay.ground.minY && j[1] <= overlay.ground.maxY);
  assert.deepEqual(poseLayout([standing("mid", "A", 0, -8)], "overlay").ground, STAGE_GROUND);
});
