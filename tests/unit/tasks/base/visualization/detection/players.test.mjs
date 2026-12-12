import { test } from "node:test";
import assert from "node:assert/strict";
import { drawPlayers } from "../../../../../../src/tasks/base/visualization/detection/static/players.mjs";

test("raw tracks without joints draw their boxes even with pose drawing enabled", () => {
  const boxes = [], lines = [];
  const ctx = {
    save() {}, restore() {}, beginPath() {}, stroke() {}, moveTo() {},
    strokeRect(...rect) { boxes.push(rect); },
    lineTo(...xy) { lines.push(xy); },
  };
  const person = { id: "raw_9", box: [5, 7, 24, 44], keypoints: null };
  const options = { players: true, boxes: true, pose: true };
  drawPlayers(ctx, [person], options, 1);
  assert.deepEqual(boxes, [[5, 7, 19, 37]]);
  assert.deepEqual(lines, []);
  const points = Array.from({length: 17}, (_, i) => [i + 6, i + 8, 0.9]);
  drawPlayers(ctx, [{ ...person, id: "player_1", keypoints: points }], options, 1);
  assert.deepEqual(lines[0], [12, 14]);
});
