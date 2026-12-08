import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { test } from "node:test";

import { decodeRallyScene, SCENE_SCHEMA, type SceneDescriptor } from "../src/lib/scene-asset";

const MATCH_MANIFEST_SHA256 = "24d1c297f9a5e37a9eee461264036a31f0029fc4b1dbbc68bc3993c6a401c955";

/** Two frames, one player, two points: values chosen so every index is distinct. */
function tiny(): { descriptor: SceneDescriptor; buffer: ArrayBuffer } {
  const body = [
    [1, -2, 3, 4, 5, 6000],
    [-7, 8, 9, 10, -11, 12],
  ].flat();
  const ball = [100, 200, 300, -400, 500, 32767];
  const values = Int16Array.from([...body, ...ball]);
  const buffer = new ArrayBuffer(values.length * 2);
  const view = new DataView(buffer);
  values.forEach((v, i) => view.setInt16(i * 2, v, true));
  return {
    buffer,
    descriptor: {
      schema: SCENE_SCHEMA,
      fps: 30,
      frame_count: 2,
      player_count: 1,
      points_per_body: 2,
      layout: [
        { name: "body_positions", dtype: "int16", unit: "mm", shape: [2, 1, 2, 3], byte_offset: 0 },
        { name: "ball_positions", dtype: "int16", unit: "mm", shape: [2, 3], byte_offset: 24 },
      ],
      events: [{ frame: 0.5, kind: "bounce", position_m: [0, 0, 0] }],
      payload: { file: "rally.bin", bytes: buffer.byteLength, sha256: "" },
    },
  };
}

test("decodes little-endian millimetres into metres in layout order", () => {
  const { descriptor, buffer } = tiny();
  const scene = decodeRallyScene(descriptor, buffer);
  assert.deepEqual(Array.from(scene.bodies), [0.001, -0.002, 0.003, 0.004, 0.005, 6, -0.007, 0.008, 0.009, 0.01, -0.011, 0.012].map(Math.fround));
  assert.deepEqual(Array.from(scene.ball), [0.1, 0.2, 0.3, -0.4, 0.5, 32.767].map(Math.fround));
  assert.equal(scene.frameCount, 2);
  assert.equal(scene.fps, 30);
});

test("refuses a payload or layout that disagrees with the descriptor", () => {
  const cases: [string, (d: SceneDescriptor) => void, RegExp][] = [
    ["schema", (d) => (d.schema = "tennis_web_site_scene_v0"), /schema/],
    ["byte count", (d) => (d.payload.bytes += 2), /payload is 36 bytes/],
    ["shape", (d) => (d.layout[0].shape = [2, 2, 1, 3]), /body_positions shape/],
    ["dtype", (d) => (d.layout[1].dtype = "float32"), /int16 millimetres/],
    ["overlap", (d) => (d.layout[1].byte_offset = 22), /overlaps/],
    ["missing entry", (d) => (d.layout = d.layout.slice(0, 1)), /one ball_positions entry/],
    ["event range", (d) => (d.events[0].frame = 1.5), /outside \[0, 1\]/],
    ["event kind", (d) => ((d.events[0] as { kind: string }).kind = "volley"), /Unknown ball event kind/],
  ];
  for (const [name, mutate, message] of cases) {
    const { descriptor, buffer } = tiny();
    mutate(descriptor);
    assert.throws(() => decodeRallyScene(descriptor, buffer), message, name);
  }
});

test("the committed rally asset decodes and matches its recorded digest and source", () => {
  const descriptor = JSON.parse(readFileSync(new URL("../public/scene/rally.json", import.meta.url), "utf8"));
  const bytes = readFileSync(new URL(`../public/scene/${descriptor.payload.file}`, import.meta.url));
  assert.equal(createHash("sha256").update(bytes).digest("hex"), descriptor.payload.sha256);
  assert.equal(descriptor.source.manifest_sha256, MATCH_MANIFEST_SHA256);
  const scene = decodeRallyScene(descriptor, bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength));
  assert.equal(scene.bodies.length, scene.frameCount * scene.playerCount * scene.pointsPerBody * 3);
  assert.ok(scene.events.some((e) => e.kind === "bounce"));
});
