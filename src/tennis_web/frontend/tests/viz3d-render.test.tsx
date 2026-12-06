import assert from "node:assert/strict";
import test from "node:test";
import { renderToStaticMarkup } from "react-dom/server";
import * as THREE from "three";
import { Line2 } from "three/examples/jsm/lines/Line2.js";
import type { LineMaterial } from "three/examples/jsm/lines/LineMaterial.js";

import { PoseBackView, PositionTopView, TrajectoryTopView } from "../src/components/viz3d/fallback/top-views";
import { OrbitRig } from "../src/components/viz3d/three/orbit-rig";
import { PanelCameras, type PanelGl, type PanelRegistry, renderPanels } from "../src/components/viz3d/three/panel-render";
import { buildHighlightGroup } from "../src/components/viz3d/three/trajectory-layer";
import { backViewFrame } from "../src/lib/viz3d/back-view";
import { type CourtVec3, courtToWorld, type GroundRect, STAGE_GROUND } from "../src/lib/viz3d/coords";
import { OUTCOME_CATEGORIES } from "../src/lib/viz3d/outcome";
import {
  framingAspect,
  type PanelLayout,
  panelRect,
  type PanelView,
  posePanelLayout,
  positionPanelLayout,
  SERVE_PANELS,
} from "../src/lib/viz3d/panels";
import { densityBySide, MAX_POSITION_GROUPS, positionFrame, type PositionSample, preparePositions } from "../src/lib/viz3d/positions";
import { layoutServes, serveToTrajectory } from "../src/lib/viz3d/serves";
import { jointIndex, type PoseSequence, poseLayout, SKELETONS } from "../src/lib/viz3d/skeleton";
import { labPositions, labServes, labSwings, labTrajectories, type SwingSet } from "../src/lib/viz3d/synthetic/lab";
import { POSITION_PHASES } from "../src/lib/viz3d/synthetic/positions";
import { trajectoryFrame, trajectoryProblem, type TrajectoryItem } from "../src/lib/viz3d/trajectories";
import {
  CAMERA_FAR_M,
  CAMERA_FOV_DEG,
  CAMERA_NEAR_M,
  type CameraPose,
  ORBIT_DISTANCE_M,
  poseDistance,
  presetPose,
  type ViewFocus,
  type ViewPreset,
  VIEW_PRESETS,
} from "../src/lib/viz3d/view";

/** Where a court point lands on `camera`'s picture (NDC: on screen within ±1, in front with |z| <= 1). */
function ndc(camera: THREE.Camera, p: CourtVec3) {
  return new THREE.Vector3(...courtToWorld(p)).project(camera);
}

function onScreen(camera: THREE.Camera, p: CourtVec3) {
  const q = ndc(camera, p);
  return Math.abs(q.x) <= 1 && Math.abs(q.y) <= 1 && Math.abs(q.z) <= 1;
}

function place(camera: THREE.PerspectiveCamera, pose: CameraPose) {
  camera.position.set(...courtToWorld(pose.position));
  camera.lookAt(new THREE.Vector3(...courtToWorld(pose.target)));
  camera.updateMatrixWorld();
}

/** A renderer stand-in: what each draw saw (visible panel groups and a snapshot of the camera). */
function recorder(registry: PanelRegistry) {
  const draws: { visible: number[]; camera: THREE.PerspectiveCamera }[] = [];
  const gl: PanelGl & { viewport: number[] } = {
    viewport: [],
    setScissorTest() {},
    clear() {},
    setViewport(x, y, w, h) {
      gl.viewport = [x, y, w, h];
    },
    setScissor() {},
    render(_scene, camera) {
      const visible = [...registry].filter(([, group]) => group.visible).map(([index]) => index);
      draws.push({ visible, camera: (camera as THREE.PerspectiveCamera).clone() });
    },
  };
  return { gl, draws };
}

test("panels draw with cameras of their own, and back in one view every joint is on screen", () => {
  const size = { width: 1100, height: 540 };
  const three = labSwings("across_ends");
  const four = [...three, { ...three[0], id: "again" }];
  const cases: [PoseSequence[], PanelLayout][] = [
    [three, { cols: 3, rows: 1, gapPx: 6 }],
    [three, { cols: 2, rows: 2, gapPx: 6 }],
    [four, { cols: 4, rows: 1, gapPx: 6 }],
  ];
  for (const [sequences, layout] of cases) {
    const panels = poseLayout(sequences, "panels");
    const overlay = poseLayout(sequences, "overlay");
    // R3F gives the shared camera the canvas's aspect.
    const shared = new THREE.PerspectiveCamera(CAMERA_FOV_DEG, size.width / size.height, 0.3, 300);
    const rect = panelRect(layout, size.width, size.height, 0);
    place(shared, presetPose("behind_a", rect.w / rect.h, panels.focus));
    const before = { projection: shared.projectionMatrix.clone(), aspect: shared.aspect, position: shared.position.clone(), quaternion: shared.quaternion.clone() };

    const registry: PanelRegistry = new Map();
    const scene = new THREE.Scene();
    panels.panels.forEach((panel, i) => {
      const group = new THREE.Group();
      group.userData.view = panel.view;
      registry.set(i, group);
      scene.add(group);
    });
    const { gl, draws } = recorder(registry);
    renderPanels(gl, scene, shared, size, layout, registry, new PanelCameras());
    renderPanels(gl, scene, shared, size, layout, registry, new PanelCameras());

    assert.equal(draws.length, 2 * panels.panels.length, "the empty cell of 2 × 2 is not drawn");
    draws.forEach(({ visible, camera }, k) => {
      const i = k % panels.panels.length;
      assert.deepEqual(visible, [i], "only the panel being drawn is shown");
      assert.ok(Math.abs(camera.aspect - rect.w / rect.h) < 1e-9);
      // Each panel's camera sees its own player whole, wherever on the court they stand.
      for (const s of panels.panels[i].sequences)
        for (const f of s.frames) for (const j of f.joints) if (j) assert.ok(onScreen(camera, j), `${layout.cols}×${layout.rows} panel ${i} ${s.id} t=${f.t}`);
    });
    // Nothing shared is left changed: the camera, the groups, the viewport.
    assert.equal(shared.aspect, before.aspect);
    assert.deepEqual(shared.projectionMatrix.elements, before.projection.elements);
    assert.ok(shared.position.equals(before.position) && shared.quaternion.equals(before.quaternion));
    for (const group of registry.values()) assert.equal(group.visible, true);
    assert.deepEqual(gl.viewport, [0, 0, size.width, size.height]);

    // Switch to one overlaid view (the panels are gone; the same camera draws the whole canvas).
    for (const { id } of VIEW_PRESETS) {
      place(shared, presetPose(id, shared.aspect, overlay.focus));
      for (const s of overlay.panels[0].sequences)
        for (const f of s.frames)
          for (const j of f.joints) {
            if (!j) continue;
            const q = ndc(shared, j);
            assert.ok(onScreen(shared, j), `overlay ${id} after ${layout.cols}×${layout.rows}: ${s.id} t=${f.t} NDC ${q.x.toFixed(2)},${q.y.toFixed(2)}`);
          }
    }
    if (layout.cols === 4) {
      // The check can fail: had the panel's aspect stayed on the shared camera (the review's case), joints would be cut off.
      const stale = shared.clone();
      stale.aspect = rect.w / rect.h;
      stale.updateProjectionMatrix();
      const cut = overlay.panels[0].sequences.some((s) => s.frames.some((f) => f.joints.some((j) => j !== null && !onScreen(stale, j))));
      assert.ok(cut, "a stale panel aspect cuts joints off");
    }
  }
});

/**
 * Canvas sizes (CSS px) of a 3D part: a 390 px phone (the page's padding and
 * `clamp(320px, 60vh, 600px)` of an 844 px screen), a 320 px phone at the
 * smallest height, a tablet and a desktop.
 */
const CANVASES = [
  { name: "390px", width: 358, height: 506 },
  { name: "320px", width: 288, height: 320 },
  { name: "768px", width: 736, height: 600 },
  { name: "1440px", width: 1100, height: 540 },
] as const;
type Canvas = (typeof CANVASES)[number];

/** What one panel draws: its camera's move (`PanelView`) and the points it must keep in view. */
interface PanelContent {
  view: PanelView | null;
  points: CourtVec3[];
}

/**
 * Places the camera the way a part does (`CameraRig`: framing, then the
 * preset, then frames of the orbit controls) and checks every point of every
 * panel against that panel's camera (`PanelCameras`, as drawn).
 */
/** What a part frames: the presets' focus and the ground drawn (`CourtFrame`, or a pose layout's). */
interface Framing {
  focus: ViewFocus | null;
  ground: GroundRect;
}

function placeLikeAPart(canvas: Canvas, layout: PanelLayout | null, { focus, ground }: Framing, preset: ViewPreset) {
  // The stage's camera, with the canvas's aspect as R3F sets it.
  const camera = new THREE.PerspectiveCamera(CAMERA_FOV_DEG, canvas.width / canvas.height, CAMERA_NEAR_M, CAMERA_FAR_M);
  const rig = new OrbitRig(camera);
  rig.configure({ interactive: true, wheelZoom: true, coarsePointer: false, reducedMotion: false });
  const aspect = framingAspect(layout, canvas.width, canvas.height);
  rig.setFraming(aspect, focus, ground);
  rig.goToPreset(preset, false);
  for (let frame = 0; frame < 3; frame++) rig.update(1 / 60, frame * 16);
  return { camera, rig, aspect };
}

/** Points of each panel off its camera's picture (as drawn: `PanelCameras`). */
function offScreen(camera: THREE.PerspectiveCamera, canvas: Canvas, layout: PanelLayout | null, panels: PanelContent[]) {
  const cameras = new PanelCameras();
  return panels.map(({ view, points }, i) => {
    const panelCamera = layout ? cameras.sync(i, camera, panelRect(layout, canvas.width, canvas.height, i), view) : camera;
    return points.filter((p) => !onScreen(panelCamera, p)).map((p) => ({ p, at: ndc(panelCamera, p) }));
  });
}

function checkPreset(label: string, canvas: Canvas, layout: PanelLayout | null, framing: Framing, panels: PanelContent[], preset: ViewPreset) {
  const { camera, rig, aspect } = placeLikeAPart(canvas, layout, framing, preset);
  // The controls kept the preset: neither its distance nor its centre was held back.
  const pose = presetPose(preset, aspect, framing.focus);
  const target = new THREE.Vector3(...courtToWorld(pose.target));
  assert.ok(rig.controls.target.distanceTo(target) < 1e-6, `${label}: the orbit moved the preset's centre`);
  assert.ok(Math.abs(camera.position.distanceTo(rig.controls.target) - poseDistance(pose)) < 1e-6, `${label}: the orbit changed the preset's distance`);
  assert.ok(camera.position.distanceTo(new THREE.Vector3(...courtToWorld(pose.position))) < 1e-6, `${label}: the orbit moved the camera off the preset`);
  // The far plane keeps the whole ground drawn (it may reach off the picture, but is never clipped away).
  const { minX, maxX, minY, maxY } = framing.ground;
  for (const corner of [[minX, minY, 0], [minX, maxY, 0], [maxX, minY, 0], [maxX, maxY, 0]] as CourtVec3[])
    assert.ok(camera.position.distanceTo(new THREE.Vector3(...courtToWorld(corner))) < camera.far, `${label}: the ground's corner ${corner} is beyond the far plane`);
  offScreen(camera, canvas, layout, panels).forEach((off, i) => {
    const e = off[0];
    assert.equal(off.length, 0, `${label} panel ${i}: ${off.length}/${panels[i].points.length} off screen, e.g. ${e?.p} at NDC ${e?.at.toArray().map((v) => v.toFixed(2))}`);
  });
  return panels.reduce((n, p) => n + p.points.length, 0);
}

test("every preset, through the real orbit controls, keeps every drawn position in view (1 to 4 panels, phone to desktop)", () => {
  const lab = labPositions();
  // Won/lost as the lab page compares them; one group; and the most groups (won/lost × pair).
  const splits = [
    { name: "1 group", group: () => "all", groups: [{ id: "all", label: "全" }] },
    { name: "won/lost", group: (s: { group: string }) => s.group, groups: [{ id: "won", label: "得点" }, { id: "lost", label: "失点" }] },
    {
      name: "4 groups",
      group: (s: { group: string; side: string }) => `${s.group}-${s.side}`,
      groups: ["won-A", "lost-A", "won-B", "lost-B"].map((id) => ({ id, label: id })),
    },
  ];
  assert.equal(splits[2].groups.length, MAX_POSITION_GROUPS);
  let checked = 0;
  for (const { id: phase } of POSITION_PHASES)
    for (const split of splits) {
      const samples = lab.samples.filter((s) => s.phase === phase).map((s) => ({ ...s, group: split.group(s) }));
      const prepared = preparePositions(samples, split.groups, { sides: "all" });
      assert.ok(prepared.counts.drawn > 0);
      const layout = positionPanelLayout(prepared.panels.length);
      const panels = prepared.panels.map((p) => ({ view: null, points: p.samples.map((s): CourtVec3 => [s.x, s.y, 0]) }));
      const framing = positionFrame(samples);
      for (const canvas of CANVASES)
        for (const { id } of VIEW_PRESETS) checked += checkPreset(`positions ${phase} ${split.name} ${canvas.name} ${id}`, canvas, layout, framing, panels, id);
    }
  assert.ok(checked > 10_000);
});

test("the review's case: the side view of the won/lost positions on a 390 px phone is farther than the usual orbit limit", () => {
  const canvas = CANVASES[0];
  const samples = labPositions().samples.filter((s) => s.phase === "serve_contact");
  const prepared = preparePositions(samples, [{ id: "won", label: "得点" }, { id: "lost", label: "失点" }], { sides: "all" });
  const layout = positionPanelLayout(2);
  const panels = prepared.panels.map((p) => ({ view: null, points: p.samples.map((s): CourtVec3 => [s.x, s.y, 0]) }));
  assert.equal(prepared.counts.drawn, 120);
  const { camera, rig } = placeLikeAPart(canvas, layout, positionFrame(samples), "side");
  const distance = camera.position.distanceTo(rig.controls.target);
  assert.ok(distance > ORBIT_DISTANCE_M.max + 40, `${distance}`);
  assert.deepEqual(offScreen(camera, canvas, layout, panels).map((off) => off.length), [0, 0]);
  // The check can fail: held at the usual limit (as before), the controls pull the camera in and about half the positions leave the picture.
  rig.controls.maxDistance = ORBIT_DISTANCE_M.max;
  rig.update(1 / 60, 100);
  assert.ok(Math.abs(camera.position.distanceTo(rig.controls.target) - ORBIT_DISTANCE_M.max) < 1e-6);
  const cut = offScreen(camera, canvas, layout, panels).reduce((n, off) => n + off.length, 0);
  assert.ok(cut > 40, `${cut} cut off at the usual limit`);
});

test("every preset, through the real orbit controls, keeps every drawn serve and shot in view", () => {
  const sampled = (items: readonly TrajectoryItem[]) =>
    items.filter((item) => trajectoryProblem(item) === null).flatMap((item) => item.segments.flatMap((segment) => segment.map(([, x, y, z]): CourtVec3 => [x, y, z])));
  let checked = 0;
  for (const [server, serves] of Object.entries(labServes()))
    for (const display of ["grid", "overlay"] as const) {
      const { panels } = layoutServes(serves, { display, serveNumber: "all", serveSide: "all" });
      const layout = display === "grid" ? SERVE_PANELS : null;
      const content = panels.map((p) => ({ view: null, points: sampled(p.items) }));
      const framing = trajectoryFrame(serves.map(serveToTrajectory));
      for (const canvas of CANVASES)
        for (const { id } of VIEW_PRESETS) checked += checkPreset(`serves ${server} ${display} ${canvas.name} ${id}`, canvas, layout, framing, content, id);
    }
  // The lab's shots, and a high lob landing deep beyond the baseline (outside the court's own box).
  const lob: TrajectoryItem = {
    id: "lob",
    segments: [Array.from({ length: 30 }, (_, i): [number, number, number, number] => [i / 20, 1, -11 + i, 1 + 9 * Math.sin((Math.PI * i) / 29)])],
    category: "won",
    bounce: { x: 1, y: 18, call: "out", source: "estimated" },
    point: null,
    label: "lob",
    details: [],
  };
  const shots = [...Object.values(labTrajectories()).flatMap((t) => t.items), lob];
  const points = [...sampled(shots), [1, 18, 0] as CourtVec3];
  for (const canvas of CANVASES)
    for (const { id } of VIEW_PRESETS) checked += checkPreset(`shots ${canvas.name} ${id}`, canvas, null, trajectoryFrame(shots), [{ view: null, points }], id);
  assert.ok(checked > 10_000);
});

test("every preset, through the real orbit controls, keeps every joint in view, side by side and overlaid", () => {
  const sets: SwingSet[] = ["same_spot", "across_ends", "lone_frame"];
  for (const set of sets)
    for (const arrangement of ["panels", "overlay"] as const) {
      const pose = poseLayout(labSwings(set), arrangement);
      const panels = pose.panels.map((p) => ({ view: p.view, points: p.sequences.flatMap((s) => s.frames.flatMap((f) => f.joints.filter((j): j is CourtVec3 => j !== null))) }));
      // The view picks the columns by the screen's width; either may meet any canvas here.
      for (const wide of [false, true]) {
        const layout = posePanelLayout(pose.panels.length, wide);
        for (const canvas of CANVASES)
          for (const { id } of VIEW_PRESETS) checkPreset(`pose ${set} ${arrangement} wide=${wide} ${canvas.name} ${id}`, canvas, layout, pose, panels, id);
      }
    }
});

test("panel groups get their own visibility back even when a draw fails", () => {
  const registry: PanelRegistry = new Map([0, 1].map((i) => [i, new THREE.Group()]));
  registry.get(1)!.visible = false;
  const { gl } = recorder(registry);
  gl.render = () => {
    throw new Error("context lost");
  };
  const shared = new THREE.PerspectiveCamera(CAMERA_FOV_DEG, 2, 0.3, 300);
  assert.throws(() => renderPanels(gl, new THREE.Scene(), shared, { width: 800, height: 400 }, { cols: 2, rows: 1, gapPx: 6 }, registry, new PanelCameras()), /context lost/);
  assert.deepEqual([...registry.values()].map((g) => g.visible), [true, false]);
  assert.deepEqual(gl.viewport, [0, 0, 800, 400]);
});

/** A COCO17 figure standing at x = 0, y = -10, with every joint present. */
function figure(): (CourtVec3 | null)[] {
  return SKELETONS.coco17.joints.map((name): CourtVec3 => {
    const lr = name.startsWith("left_") ? -0.2 : name.startsWith("right_") ? 0.2 : 0;
    const z = /ankle/.test(name) ? 0.05 : /knee/.test(name) ? 0.5 : /hip/.test(name) ? 0.95 : 1.5;
    return [lr, -10, z];
  });
}

function sequence(frames: (CourtVec3 | null)[][]): PoseSequence {
  return {
    id: "s",
    label: "テストの打球",
    side: "A",
    color: "#cc0000",
    skeleton: "coco17",
    fps: 10,
    frames: frames.map((joints, i) => ({ t: i / 10, joints })),
    contactWindow: null,
    qualityNotes: [],
    ball: null,
    point: null,
  };
}

function backView(s: PoseSequence, time: number, ghostTimes: number[]) {
  return renderToStaticMarkup(<PoseBackView sequences={[s]} behind="A" time={time} ghostTimes={ghostTimes} title="t" frame={backViewFrame([s])} />);
}

/** The markup of the first `<g data-testid="…">` group (they do not nest). */
function group(html: string, testId: string): string | null {
  return new RegExp(`<g data-testid="${testId}"[^>]*>(.*?)</g>`).exec(html)?.[1] ?? null;
}

const count = (html: string, pattern: RegExp) => [...html.matchAll(pattern)].length;

test("the 2D back view draws a joint whose neighbours are missing", () => {
  const wrist = jointIndex("coco17", "right_wrist");
  const wristOnly = figure().map((p, i) => (i === wrist ? p : null));
  const html = backView(sequence([figure(), wristOnly]), 0.1, []);
  const now = group(html, "pose-figure");
  assert.ok(now, html);
  assert.equal(count(now, /<line /g), 0, "no bone without both ends");
  assert.equal(count(now, /data-joint/g), 1, "the wrist is a dot");
  assert.equal(count(now, /<circle /g), 1, "and no head");
  // A full frame: every body joint is a dot (the face joints make the head).
  const full = group(backView(sequence([figure(), wristOnly]), 0, []), "pose-figure")!;
  assert.equal(count(full, /data-joint/g), 17 - SKELETONS.coco17.head.length);
  assert.equal(count(full, /<line /g), SKELETONS.coco17.bones.length);
});

test("the 2D back view keeps the ghosts when the figure is missing at the current time", () => {
  const lost = figure().map(() => null);
  const s = sequence([figure(), lost]);
  const html = backView(s, 0.1, [0]);
  assert.equal(group(html, "pose-figure"), null, "no figure at a missing frame");
  const ghost = group(html, "pose-ghost");
  assert.ok(ghost, html);
  assert.equal(count(ghost, /<line /g), SKELETONS.coco17.bones.length);
  assert.equal(count(ghost, /data-joint/g), 17);
  assert.match(html, /この時刻の姿勢なし: テストの打球/);
  assert.match(html, /薄い線は固定時刻の姿勢/);
  assert.doesNotMatch(html, /この時刻の姿勢はありません/);
  // With no ghost either, the view says there is nothing to draw.
  assert.match(backView(s, 0.1, []), /この時刻の姿勢はありません/);
});

/** The view box of the markup's first `<svg>`, as a rectangle in SVG units. */
function viewBoxOf(html: string) {
  const m = /<svg[^>]*viewBox="([^"]+)"/.exec(html);
  assert.ok(m, html.slice(0, 200));
  const [minX, minY, width, height] = m[1].split(" ").map(Number);
  return { minX, minY, maxX: minX + width, maxY: minY + height };
}

/** A number attribute of one tag (`\s` before the name, so `x` is not read from `cx` nor `width` from `stroke-width`). */
function attr(tag: string, name: string): number {
  const m = new RegExp(`\\s${name}="([^"]+)"`).exec(tag);
  assert.ok(m, `${name} in ${tag}`);
  return Number(m[1]);
}

/**
 * Every mark a `CourtSvg` draws in court metres (inside its `scale(1,-1)`
 * group): circles, rectangles, polygons and polylines, each with its extent.
 */
function courtMarks(html: string) {
  const start = html.indexOf('<g transform="scale(1,-1)">');
  assert.ok(start >= 0, "a court drawing");
  const inner = html.slice(start, html.lastIndexOf("</svg>"));
  return [...inner.matchAll(/<(circle|rect|polygon|polyline)\b[^>]*>/g)].map(([tag, kind]) => {
    let xs: number[];
    let ys: number[];
    if (kind === "circle") {
      const [cx, cy, r] = [attr(tag, "cx"), attr(tag, "cy"), attr(tag, "r")];
      xs = [cx - r, cx + r];
      ys = [cy - r, cy + r];
    } else if (kind === "rect") {
      const [x, y] = [attr(tag, "x"), attr(tag, "y")];
      xs = [x, x + attr(tag, "width")];
      ys = [y, y + attr(tag, "height")];
    } else {
      const points = /points="([^"]+)"/.exec(tag)![1].trim().split(/\s+/).map((p) => p.split(",").map(Number));
      xs = points.map((p) => p[0]);
      ys = points.map((p) => p[1]);
    }
    for (const v of [...xs, ...ys]) assert.ok(Number.isFinite(v), tag);
    return { tag, minX: Math.min(...xs), maxX: Math.max(...xs), minY: Math.min(...ys), maxY: Math.max(...ys) };
  });
}

/** The marks reaching outside the picture: the court group flips y, so court y is −y in the view box. */
function marksOutside(html: string) {
  const box = viewBoxOf(html);
  return courtMarks(html).filter((m) => m.minX < box.minX || m.maxX > box.maxX || -m.maxY < box.minY || -m.minY > box.maxY);
}

function courtPosition(id: string, side: "A" | "B", x: number, y: number): PositionSample {
  return { id, side, playerId: `p-${side}`, x, y, quality: "observed", group: "won", label: id, point: null };
}

function positionMarkup(samples: readonly PositionSample[], ground: GroundRect, showDensity: boolean) {
  const prepared = preparePositions(samples, [{ id: "won", label: "得点" }], { sides: "all" });
  const panel = prepared.panels[0]?.samples ?? [];
  const density = showDensity ? densityBySide(panel, "all", ground) : [];
  const scaleMax = Math.max(0, ...density.map((d) => d.grid.max));
  return renderToStaticMarkup(
    <PositionTopView samples={panel} density={density} scaleMax={scaleMax} showPoints showDensity={showDensity} selectedId={null} title="t" ground={ground} />,
  );
}

test("the review's case: the 2D positions draw a player behind the stage inside the picture, with its density", () => {
  const samples = [
    courtPosition("deep", "A", 0, -18),
    courtPosition("wide", "B", 9, 4),
    courtPosition("near", "B", -1, 11),
    // No play reaches it: counted out of range, not drawn and not widening the picture.
    courtPosition("far", "A", 0, -40),
  ];
  const frame = positionFrame(samples);
  const html = positionMarkup(samples, frame.ground, true);
  assert.deepEqual(marksOutside(html).map((m) => m.tag), []);
  // Every position in range is a mark (all observed: one circle each), the deep one where it is.
  const marks = [...group(html, "position-marks")!.matchAll(/<circle [^>]*>/g)].map(([tag]) => [attr(tag, "cx"), attr(tag, "cy")]);
  assert.deepEqual(marks, [
    [0, -18],
    [9, 4],
    [-1, 11],
  ]);
  // Its density is drawn around it (the review saw an empty grid), beyond the old fixed edge.
  const cells = group(html, "density-cells")!;
  const near = [...cells.matchAll(/<rect [^>]*>/g)].filter(([tag]) => Math.abs(attr(tag, "y") + attr(tag, "height") / 2 + 18) < 0.3 && Math.abs(attr(tag, "x")) < 0.5);
  assert.ok(near.length > 0, "density cells at the deep position");
  assert.ok(viewBoxOf(html).maxY > -STAGE_GROUND.minY, "the picture reaches beyond the stage");
  // The check itself: the old fixed picture (the stage) leaves the deep position outside.
  const old = positionMarkup(samples, STAGE_GROUND, false);
  assert.deepEqual(
    marksOutside(old).map((m) => [attr(m.tag, "cx"), attr(m.tag, "cy")]),
    [
      [0, -18],
      [9, 4],
    ],
    "the deep and the wide positions fall outside the stage's picture",
  );
  // Every lab phase stays inside its own picture too.
  for (const phase of POSITION_PHASES) {
    const lab = labPositions().samples.filter((s) => s.phase === phase.id);
    const labHtml = positionMarkup(lab.map((s) => ({ ...s, group: "won" })), positionFrame(lab).ground, true);
    assert.deepEqual(marksOutside(labHtml).map((m) => m.tag), [], phase.id);
  }
});

test("the review's case: the 2D trajectories and serves draw an out landing behind the stage inside the picture", () => {
  const lob: TrajectoryItem = {
    id: "lob",
    category: "won",
    segments: [
      [
        [0, 0, -10, 1],
        [0.6, 0, 4, 9],
        [1.2, 0, 17, 0.5],
      ],
    ],
    bounce: { x: 0, y: 18, call: "out", source: "observed" },
    point: null,
    label: "lob",
  };
  const wide: TrajectoryItem = { ...lob, id: "wide", bounce: { x: -9, y: 8, call: "out", source: "estimated" } };
  const items = [lob, wide];
  for (const i of items) assert.equal(trajectoryProblem(i), null);
  const render = (list: readonly TrajectoryItem[], ground: GroundRect) =>
    renderToStaticMarkup(<TrajectoryTopView items={list} categories={OUTCOME_CATEGORIES} selectedId={null} title="t" ground={ground} />);
  const html = render(items, trajectoryFrame(items).ground);
  assert.deepEqual(marksOutside(html).map((m) => m.tag), []);
  assert.equal(count(html, /data-mark="square-filled"/g), 1, "the observed out landing");
  assert.equal(count(html, /data-mark="square-ring"/g), 1, "the estimated out landing");
  // The check itself: on the stage's fixed picture both landings (and the lob's end) fall outside.
  assert.ok(marksOutside(render(items, STAGE_GROUND)).length >= 2);
  // The lab's shots and serves, each on its display's picture (the serve view's four panels share one).
  const shots = Object.values(labTrajectories()).flatMap((t) => t.items);
  assert.deepEqual(marksOutside(render(shots, trajectoryFrame(shots).ground)).map((m) => m.tag), []);
  for (const serves of Object.values(labServes())) {
    const asItems = serves.map(serveToTrajectory);
    const { panels } = layoutServes(serves, { display: "overlay", serveNumber: "all", serveSide: "all" });
    assert.deepEqual(marksOutside(render(panels[0].items, trajectoryFrame(asItems).ground)).map((m) => m.tag), []);
  }
});

test("the review's case: narrowing the viewport refits the active side preset so every position stays on screen, while keeping manual orbits", () => {
  const raw = labPositions().samples.filter((s) => s.phase === "serve_contact");
  const prepared = preparePositions(
    raw,
    [
      { id: "won", label: "得点" },
      { id: "lost", label: "失点" },
    ],
    { sides: "all" },
  );
  const samples = prepared.panels.flatMap((p) => p.samples);
  assert.ok(samples.length > 0);
  const frame = positionFrame(samples);
  const layout = positionPanelLayout(prepared.panels.length);
  const wideAspect = framingAspect(layout, 1440, 480);
  const narrowAspect = framingAspect(layout, 342, 400);

  const camera = new THREE.PerspectiveCamera(CAMERA_FOV_DEG, wideAspect, CAMERA_NEAR_M, CAMERA_FAR_M);
  const rig = new OrbitRig(camera);
  rig.setFraming(wideAspect, frame.focus, frame.ground);
  rig.goToPreset("side", false);
  camera.aspect = wideAspect;
  camera.updateProjectionMatrix();
  camera.updateMatrixWorld();
  for (const s of samples) assert.ok(onScreen(camera, [s.x, s.y, 0]), `wide ${s.id}`);

  // Narrowing from desktop to phone width updates the active preset distance so all 120 points stay on screen.
  rig.setFraming(narrowAspect, frame.focus, frame.ground);
  camera.aspect = narrowAspect;
  camera.updateProjectionMatrix();
  camera.updateMatrixWorld();
  for (const s of samples) assert.ok(onScreen(camera, [s.x, s.y, 0]), `narrow ${s.id}`);

  // Once the user starts orbiting manually, a resize keeps their chosen camera position instead of snapping back.
  rig.controls.dispatchEvent({ type: "start" } as never);
  const manualPos = camera.position.clone().add(new THREE.Vector3(1.5, 0.5, 0));
  camera.position.copy(manualPos);
  rig.setFraming(wideAspect, frame.focus, frame.ground);
  assert.ok(camera.position.distanceTo(manualPos) < 1e-9, "manual orbit preserved across resize");
});

test("the review's case: 3D highlight keeps dashed styling for unresolved-outcome trajectories", () => {
  const dashedCat = OUTCOME_CATEGORIES.find((c) => c.dashed);
  assert.ok(dashedCat, "OUTCOME_CATEGORIES includes a dashed unresolved category");
  const unresolved: TrajectoryItem = {
    id: "u1",
    category: dashedCat.id,
    segments: [
      [
        [0, 0, -8, 1],
        [0.4, 1, 0, 2.2],
        [0.8, 2, 8, 0.2],
      ],
    ],
    bounce: { x: 2, y: 8, call: "in", source: "observed" },
    point: null,
    label: "unresolved shot",
  };

  const dashedGroup = buildHighlightGroup(unresolved, new THREE.Color(dashedCat.color), true);
  const dashedLines = dashedGroup.children.filter((o): o is Line2 => o instanceof Line2);
  // 3 trajectory lines (shadow, halo, line) + 2 vertical drop lines.
  assert.equal(dashedLines.length, 5);
  for (const line of dashedLines.slice(0, 3)) {
    const mat = line.material as LineMaterial;
    assert.equal(mat.dashed, true, "highlighted unresolved trajectory must stay dashed");
    assert.ok(line.geometry.getAttribute("instanceDistanceStart"), "line distances must be computed for dashed Line2");
  }

  const solidGroup = buildHighlightGroup({ ...unresolved, category: "won" }, new THREE.Color("#2563eb"), false);
  const solidLines = solidGroup.children.filter((o): o is Line2 => o instanceof Line2);
  for (const line of solidLines.slice(0, 3)) {
    assert.equal((line.material as LineMaterial).dashed, false, "confirmed trajectory stays solid");
  }
});
