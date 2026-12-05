import assert from "node:assert/strict";
import test from "node:test";
import { renderToStaticMarkup } from "react-dom/server";
import * as THREE from "three";

import { PoseBackView } from "../src/components/viz3d/fallback/top-views";
import { PanelCameras, type PanelGl, type PanelRegistry, renderPanels } from "../src/components/viz3d/three/panel-render";
import { backViewFrame } from "../src/lib/viz3d/back-view";
import { type CourtVec3, courtToWorld } from "../src/lib/viz3d/coords";
import { type PanelLayout, panelRect } from "../src/lib/viz3d/panels";
import { jointIndex, type PoseSequence, poseLayout, SKELETONS } from "../src/lib/viz3d/skeleton";
import { labSwings } from "../src/lib/viz3d/synthetic/lab";
import { CAMERA_FOV_DEG, type CameraPose, presetPose, VIEW_PRESETS } from "../src/lib/viz3d/view";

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
