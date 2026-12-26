import { test } from "node:test";
import assert from "node:assert/strict";
import { jumpTarget } from "../../../../../../src/tasks/base/visualization/detection/static/review.mjs";
import { ImageViewer } from "../../../../../../src/tasks/base/visualization/detection/static/viewer.mjs";

test("review jumps are strict, bounded, and do not skip the first matching frame", () => {
  const positions = [2, 10, 11, 40];
  assert.equal(jumpTarget(positions, 0, 1), 2);
  assert.equal(jumpTarget(positions, 10, 1), 11);
  assert.equal(jumpTarget(positions, 10, -1), 2);
  assert.equal(jumpTarget(positions, 9, -1), 2);
  assert.equal(jumpTarget(positions, 2, -1), null);
  assert.equal(jumpTarget(positions, 40, 1), null);
  assert.equal(jumpTarget([], 0, 1), null);
});

test("outlined ball markers preserve point colors, screen size and hidden positions", () => {
  const drawn = [], outlines = [];
  let arc;
  const ctx = {
    setTransform() {}, fillRect() {}, save() {}, translate() {}, scale() {},
    drawImage() {}, beginPath() {}, rect() {}, clip() {}, restore() {},
    arc(x, y, radius) { arc = {x, y, radius}; },
    fill() { drawn.push({...arc, color: this.fillStyle}); },
    stroke() { outlines.push({...arc, color: this.strokeStyle, width: this.lineWidth}); },
  };
  const viewer = Object.create(ImageViewer.prototype);
  Object.assign(viewer, {
    ctx, image: {width: 1280, height: 720}, width: 640, height: 360,
    transform: {x: 0, y: 0, scale: 0.5}, people: [],
    options: {gt: true, ballPoints: true, ballDiameter: 24, players: false}, rasters: new Map(),
    gt: {points: [
      {x: 10, y: 20, state: "observed"},
      {x: 20, y: 20, state: "interpolated"},
      {x: 30, y: 20, state: "occlusion_estimated"},
      {x: 0, y: 0, state: "unresolved", visible: false},
      {x: 0, y: 0, state: "out_of_frame", visible: false},
    ]},
  });
  viewer.draw();
  assert.equal(drawn.length, 3);
  assert.equal(new Set(drawn.map((p) => p.color)).size, 3);
  assert.deepEqual(drawn.map(p => [p.x,p.y,p.radius]), [[10,20,6],[20,20,6],[30,20,6]]);
  assert.equal(outlines.length, 9);
  const [edge, ring] = outlines;
  assert.equal(ring.radius * viewer.transform.scale, 12);
  assert.equal(ring.color, drawn[0].color);
  assert.notEqual(edge.color, ring.color);
  assert.ok(edge.width > ring.width);
  outlines.length = drawn.length = 0;
  viewer.transform.scale = 2;
  viewer.configure({ballDiameter:36});
  assert.equal(outlines[0].radius, 9);
  assert.equal(drawn[0].radius, 2.25);
});

test("Meiji estimates complete the annotation stack and appear on the play timeline", async () => {
  const { composition } = await import("../../../../../../src/tasks/ball_detection/visualization/static/statistics/plots.mjs");
  const { PlayTimeline } = await import("../../../../../../src/tasks/base/visualization/detection/static/play_intervals.mjs");
  const counts = {observed: 73684 + 124268, interpolated: 1163 + 6200,
    occlusion_estimated: 412, unresolved: 13613, out_of_frame: 0,
    estimated: 48124, candidate_supported: 6320};
  const total = 273784;
  const rectangles = [];
  const element = () => ({dataset:{}, classList:{add() {}}, append() {},
    setAttribute(key, value) { this[key] = value; }, addEventListener() {}});
  const previous = globalThis.document;
  try {
    globalThis.document = {createElement: element, createElementNS(_, tag) {
      const el = element();
      if (tag === "rect") rectangles.push(el);
      return el;
    }};
    composition([{label:"Meiji", counts, total}]);
  } finally {
    if (previous === undefined) delete globalThis.document;
    else globalThis.document = previous;
  }
  const bars = rectangles.filter(r => r["data-kind"]);
  assert.equal(bars.length, 7);
  assert.deepEqual(Object.fromEntries(bars.map(r => [r["data-kind"], +r["data-value"]])), counts);
  const width = +rectangles.find(r => r["data-series"] === "Meiji").width;
  assert.ok(Math.abs(bars.reduce((sum, r) => sum + Number(r.width), 0) / width - 1) < 1e-12);
  const timeline = Object.create(PlayTimeline.prototype);
  const labels = {observed:"実測", interpolated:"補間", occlusion_estimated:"遮蔽位置推定",
    estimated:"推定", candidate_supported:"候補支持", unresolved:"位置未確定", out_of_frame:"画面外"};
  for (const [kind, label] of Object.entries(labels)) {
    timeline.data = {annotations:[{kinds:[kind], located_count: counts[kind] ? 1 : 0, evidence:true, reviewed:null}]};
    const description = timeline.describe(0);
    assert.ok(description.includes("（" + label + "）") && description.includes("レビュー未記録"), description);
  }
});
