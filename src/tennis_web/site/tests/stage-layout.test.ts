import assert from "node:assert/strict";
import { test } from "node:test";

import { loopFrame } from "../src/components/hero/stage-clock";
import { fitDistance, stageLayout } from "../src/lib/stage-layout";

test("wide screens put the ribbon left and the rally right", () => {
  const layout = stageLayout(1440, 900);
  assert.equal(layout.narrow, false);
  assert.ok(layout.ribbon.centerX < 1440 / 2 && layout.rally.centerX > 1440 / 2);
  // The ribbon fades out toward the right before the rally has fully faded in.
  assert.deepEqual(layout.ribbon.fade.slice(0, 2), [-1, 0]);
  assert.deepEqual(layout.rally.fade.slice(0, 2), [1, 0]);
});

test("phones stack the rally above the ribbon", () => {
  for (const [w, h] of [
    [390, 844],
    [900, 1200],
  ]) {
    const layout = stageLayout(w, h);
    assert.equal(layout.narrow, true, `${w}x${h}`);
    assert.ok(layout.rally.centerY < layout.ribbon.centerY);
    assert.equal(layout.rally.centerX, w / 2);
  }
  assert.throws(() => stageLayout(0, 800), /positive/);
});

test("fitDistance keeps the binding axis exactly at its share", () => {
  const vfov = 36;
  const tanV = Math.tan((vfov * Math.PI) / 360);
  // A 20 m wide, 4 m tall object on a 16:10 screen is width-bound.
  const d = fitDistance(20, 4, vfov, 1.6, 0.5, 0.9);
  assert.ok(Math.abs(20 / (2 * d * tanV * 1.6) - 0.5) < 1e-12);
  assert.ok(4 / (2 * d * tanV) < 0.9);
  // On a tall phone the same object is still width-bound: 20 / (2 tan(18deg) (390/844) 1.3).
  const phone = fitDistance(20, 4, vfov, 390 / 844, 1.3, 0.5);
  assert.ok(Math.abs(phone - 20 / (2 * tanV * (390 / 844) * 1.3)) < 1e-9);
  // A tall object on a wide screen is height-bound instead.
  assert.ok(Math.abs(fitDistance(2, 10, vfov, 1.6, 0.5, 0.8) - 10 / (2 * tanV * 0.8)) < 1e-9);
});

test("loopFrame wraps playback time over the clip without reaching the last frame", () => {
  assert.equal(loopFrame(11, 10, 0), 0);
  assert.ok(Math.abs(loopFrame(11, 10, 0.25) - 2.5) < 1e-9);
  assert.ok(Math.abs(loopFrame(11, 10, 1.25) - 2.5) < 1e-9);
  assert.ok(Math.abs(loopFrame(11, 10, -0.25) - 7.5) < 1e-9);
});
