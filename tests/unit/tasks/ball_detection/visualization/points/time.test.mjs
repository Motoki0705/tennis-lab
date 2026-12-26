import { test } from "node:test";
import assert from "node:assert/strict";
import {
  Axis,
  clock,
  inside,
} from "../../../../../../src/tasks/ball_detection/visualization/points/static/time.mjs";

function example(source) {
  return new Axis({
    source,
    first: 2,
    last: 6,
    target: [2, 6],
    time_base: "1/1000",
    fps: 25,
    pts: source
      ? [49, 80, 100, 145, 180, 220, 270, 305, 400]
      : [0, 45, 80, 120, 170],
    rows: [
      [2, true, true, [["observed", [12, 4]]]],
      [3, true, true, [["out_of_frame", null]]],
      [4, true, true, []],
      [5, false, true, [["unresolved", null]]],
      [6, true, true, [["observed", [7, 4]]]],
    ],
  });
}

test("timestamps determine margins, even on a variable-rate timeline", () => {
  const axis = example(true);
  const point = { start: 2, end: 6, before: 0.05, after: 0.035, marks: {} };
  assert.deepEqual(axis.extent(point), [1, 7]);
  assert.equal(clock(axis.time(7)), "00:00.256");
  assert.ok(inside(point, 6));
  assert.ok(!inside(point, 7));
});

test("a lob remains connected and only unresolved and additional frames are queued", () => {
  const axis = example(true);
  assert.deepEqual(axis.candidates, [
    [2, 3, true],
    [5, 6, true],
  ]);
  const point = { start: 1, end: 8, marks: { 7: { kind: "out_of_frame" } } };
  assert.deepEqual(axis.missing(point), [1, 5, 8]);
});

test("offline scrubbing clamps to the saved part of the source timeline", () => {
  const axis = example(false);
  assert.equal(axis.move(4, -10), 2);
  assert.equal(axis.move(4, 10), 6);
  assert.equal(axis.time(3), 0.045);
  axis.zoom(2, 3);
  assert.deepEqual([axis.left, axis.right], [2, 6]);
});

test("panning from a saved range keeps the selected source frame on screen", () => {
  const axis = example(true);
  axis.reveal(0);
  assert.deepEqual([axis.left, axis.right], [0, 4]);
  axis.reveal(8);
  assert.deepEqual([axis.left, axis.right], [4, 8]);
  axis.fit();
  assert.deepEqual([axis.left, axis.right], [2, 6]);
});
