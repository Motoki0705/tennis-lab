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
  axis.fit(); // Start the pan from the unpadded clip zoom.
  axis.reveal(0);
  assert.deepEqual([axis.left, axis.right], [0, 4]);
  axis.reveal(8);
  assert.deepEqual([axis.left, axis.right], [4, 8]);
  axis.fit();
  assert.deepEqual([axis.left, axis.right], [2, 6]);
});

function source() {
  return new Axis({
    key: "two",
    source: true,
    first: 500,
    last: 599,
    target: [506, 591],
    windows: [
      ["three", 800, 899, 802, 890],
      ["one", 101, 198, 108, 188],
      ["two", 500, 599, 506, 591],
      ["four", 1001, 1120, 1010, 1100],
      ["five", 1500, 1590, 1510, 1580],
    ],
    pts: Array.from({ length: 1650 }, (_, j) => 100 + j * 40),
    time_base: "1/1000",
    fps: 25,
    rows: [
      [802, true, true, [["observed", [1, 3]]]],
      [803, true, true, [["out_of_frame", null]]],
    ],
  });
}

test("one source keeps all five windows when zooming and selecting the next clip", () => {
  const a = source();
  assert.deepEqual(
    a.windows.map((w) => w[0]),
    ["one", "two", "three", "four", "five"],
  );
  assert.deepEqual([a.left, a.right], [400, 699]);
  a.zoom(0.35, 550);
  assert.equal(a.nearest(789)[0], "three");
  assert.equal(a.nextWindow(609, {})[0], "three");
  a.useWindow("three");
  assert.deepEqual([a.first, a.last, ...a.target], [800, 899, 802, 890]);
  assert.equal(a.time(805), 32.2);
  assert.deepEqual(a.candidates, [[802, 803, true]]);
  assert.equal(a.windows.length, 5);
});

test("auto advance skips finished and held clips, never jumps backwards or wraps the movie", () => {
  const a = source();
  assert.equal(
    a.nextWindow(650, {
      three: { status: "done" },
      four: { status: "held" },
    })[0],
    "five",
  );
  assert.equal(a.nextWindow(950, {})[0], "four");
  a.useWindow("five");
  assert.equal(a.nextWindow(1550, {}), undefined);
});

test("the full source can contain four saved clips or only one new candidate", () => {
  const a = source();
  a.windows.splice(-1);
  a.useWindow("four");
  assert.equal(a.nextWindow(1120, {}), undefined);
  a.windows.splice(0, 3);
  assert.equal(a.nearest(10)[0], "four");
  assert.equal(a.nearest(1649)[0], "four");
});

import { Session } from "../../../../../../src/tasks/ball_detection/visualization/points/static/session.mjs";

function fixture() {
  const session = Object.create(Session.prototype);
  const axis = source();
  axis.doc = { checks: {}, points: [] };
  return Object.assign(session, {
    axis,
    key: "two",
    entry: { recording: "game", key: "two" },
    points: [],
    check: { status: "unseen" },
    undo: [],
    redo: [],
    edits: 0,
    saved: 0,
    selected: null,
    defaults: { before: 1, after: 1, scene: "practice" },
    refresh() {},
    schedule() {},
    async flush() {
      this.saved = this.edits;
      return true;
    },
  });
}

test("two I/O pairs move forward without overwriting the first or signing it off", async () => {
  const s = fixture();
  s.edge("start", 492);
  s.edge("end", 611);
  const first = s.active().id;
  const to = await s.finishPair("next");
  assert.deepEqual(to, { key: "three", frame: 800 });
  assert.equal(s.active(), undefined);
  s.focus({ key: to.key, recording: "game" });
  s.edge("start", 788);
  s.edge("end", 868);
  assert.notEqual(s.active().id, first);
  assert.deepEqual(await s.finishPair("continue"), { key: null, frame: 869 });
  assert.deepEqual(
    s.points.map((p) => [p.origin, p.start, p.end, p.phase, p.scene]),
    [
      ["two", 492, 611, "draft", "practice"],
      ["three", 788, 868, "draft", "practice"],
    ],
  );
  await s.travel(false);
  assert.equal(s.active().end, null);
  assert.equal(s.points[0].end, 611);
});

test("save failure retains the draft for correction and no move occurs", async () => {
  const s = fixture();
  s.edge("start", 500);
  s.edge("end", 534);
  s.flush = async () => false;
  assert.equal(await s.finishPair("next"), null);
  assert.equal(s.active().end, 534);
  assert.throws(() => s.focus({ key: "three", recording: "game" }));
  assert.equal(s.key, "two");
});

test("editing during save must not trigger a delayed move", async () => {
  const s = fixture();
  s.edge("start", 490);
  s.edge("end", 610);
  assert.equal(await s.finishPair("stay"), null);
  assert.equal(s.active().start, 490);
  s.flush = async () => {
    s.edge("start", 619);
    return true;
  };
  assert.equal(await s.finishPair("next"), null);
  assert.equal(s.active().start, 619);
});
