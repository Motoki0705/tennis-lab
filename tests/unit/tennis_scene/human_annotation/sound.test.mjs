// Drawing the recordings' sound and moving from hit to hit. node --test <this file>
import {test} from 'node:test';
import assert from 'node:assert/strict';
import {Sound} from '../../../../src/tennis_scene/human_annotation/web/static/sound.js';

const RATE = 100;
function track(seconds, hits) {
  const bytes = new Uint8Array(seconds * RATE);
  for (const [time, value] of hits) bytes[Math.round(time * RATE)] = value;
  return bytes;
}
// cam1 was started 2 s before cam0, so its own clock is 2 s ahead of the shared one.
function match(offset = 2) {
  const sources = [{offset_sec: 0, duration_sec: 10}, {offset_sec: offset, duration_sec: 10}];
  return {sources, extent: [-offset, 10]};
}
function sound() {
  const result = new Sound(2);
  result.add(0, track(10, [[1, 100], [1.5, 40], [4, 100], [6, 120]]), RATE, 0.2);
  result.add(1, track(10, [[3.01, 100], [6, 100], [8, 10]]), RATE, 0.2);
  return result;
}

test('one camera is drawn on the shared clock, with nothing where it did not record', () => {
  const drawn = [...sound().camera(1, match().sources[1], [-4, 10], 14)]; // one part per second
  const near = drawn.map(value => Number.isNaN(value) ? null : Math.round(value));
  assert.deepEqual(near, [null, null, 0, 0, 0, 20, 0, 0, 20, 0, 2, 0, null, null]);
  assert.equal(new Sound(2).camera(0, match().sources[0], [0, 1], 5), null);
});

test('hits heard by every camera stand out in the mix', () => {
  const {values, start} = sound().mix(match());
  const at = time => Math.round(values[Math.round((time - start) * RATE)] * 10) / 10;
  assert.equal(at(1), 20, 'an impact reaching the cameras 10 ms apart counts fully');
  assert.equal(at(1.5), 4, 'a sound only one of two cameras heard counts half');
  assert.equal(at(-1), 0);
  const drawn = sound().mixed(match(), [0.2, 2.2], 4);
  assert.deepEqual([...drawn].map(Math.round), [0, 20, 4, 0]);
});

test('N goes to the next loud hit, not to the one being looked at', () => {
  const heard = sound(), project = match(), from = (time, direction) => {
    const hit = heard.nextHit(project, time, direction);
    return hit === null ? null : Math.round(hit * 1000) / 1000;
  };
  const first = from(-2, 1), second = from(first, 1);
  assert.deepEqual([first, second], [1.005, 4], 'halfway between the cameras');
  assert.equal(from(second, -1), first);
  assert.deepEqual([from(0.9, 1), from(1.1, -1)], [first, first], 'a hit just ahead is not skipped');
  assert.equal(from(first, -1), null);
  assert.equal(from(second, 1), null, 'the hit at 6 s was loud in one camera only');
});

test('moving a camera moves its sound', () => {
  const heard = sound(), before = heard.mix(match());
  assert.equal(heard.mix(match()), before, 'unchanged offsets reuse the mix');
  const {values, start} = heard.mix(match(3));
  assert.equal(start, -3);
  assert.ok(values[Math.round((0 - start) * RATE)] > 9, 'cam1 now hears its hit at shared time 0');
});
