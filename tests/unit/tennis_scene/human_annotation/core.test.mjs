// Time, frame and geometry rules of the annotation page. node --test <this file>
import {test} from 'node:test';
import assert from 'node:assert/strict';
import {changeBetween, clipProblems, clock, duration, fitWindow, frameAt, frameOfMediaTime, insideFrame, nextUndecided,
  panPicture, parseClock, placeIn, roundHalfEven, segmentPercent, shortName, tickStep, timeOfFrame, withOffsets, zoomPicture,
  zoomWindow} from '../../../../src/tennis_scene/human_annotation/web/static/core.js';

const camera = (offset_sec, duration_sec = 60, fps = 60000 / 1001, camera_id = 'cam0') =>
  ({camera_id, offset_sec, duration_sec, fps, frame_count: Math.round(duration_sec * fps)});
const clip = (name, start_sec, end_sec, score = null) => ({name, start_sec, end_sec, score});

test('typed times are read as people write them', () => {
  for (const [text, seconds] of [['14:07', 847], ['1:02:03.5', 3723.5], ['847.25', 847.25], ['0:00', 0], ['１４：０７', 847],
    ['−0:02.5', -2.5], ['-1:00', -60], [' 5. ', 5]]) assert.equal(parseClock(text), seconds, text);
  for (const text of ['', '14:', 'abc', '1:2:3:4', '1.2.3', '14:07pm', ':30']) assert.equal(parseClock(text), null, text);
});

test('shown times carry over instead of reaching 60 seconds', () => {
  assert.equal(clock(847), '14:07.00');
  assert.equal(clock(3723.5, 1), '1:02:03.5');
  assert.equal(clock(59.996), '1:00.00');
  assert.equal(clock(59.4, 0), '0:59');
  assert.equal(clock(-2.5), '−0:02.50');
  assert.equal(clock(-0.001), '0:00.00');
  assert.equal(duration(8.25), '8.3秒');
  assert.equal(duration(119.7), '2分00秒');
});

test('every frame has one time, so stepping never skips or repeats a picture', () => {
  const source = camera(128.709, 840);
  for (let frame = 0; frame < source.frame_count; frame++) {
    assert.equal(frameAt(source, timeOfFrame(source, frame)), frame);
    assert.equal(frameOfMediaTime(frame / source.fps, source.fps), frame);
    // Media time stamps are rounded to the container's clock (here 1/60000 s, or a coarse 1 ms).
    assert.equal(frameOfMediaTime(Math.round(frame / source.fps * 1000) / 1000, source.fps), frame);
    assert.equal(Math.floor(insideFrame(frame, source.fps) * source.fps), frame);
  }
});

test('ties go to the even frame and nothing outside the recording is shown', () => {
  assert.deepEqual([0.5, 1.5, 2.5, 3.5, -0.5, 2.4999, 2.5001].map(roundHalfEven), [0, 2, 2, 4, 0, 2, 3]);
  const source = camera(-1, 2, 8); // recorded from shared time 1 to 3; the ties are exact in binary
  assert.deepEqual([0.9, 0.9375, 1, 1.1875, 2.875, 2.9375, 3].map(time => frameAt(source, time)), [null, 0, 0, 2, 15, null, null]);
});

test('the timeline zooms around the pointer and stays inside the match', () => {
  const extent = [-20, 180];
  const view = zoomWindow([0, 100], 0.5, 25, extent);
  assert.deepEqual(view, [12.5, 62.5]);
  assert.equal((25 - view[0]) / (view[1] - view[0]), 0.25);
  assert.deepEqual(zoomWindow([0, 100], 100, 25, extent), extent);
  assert.deepEqual(zoomWindow([10, 11], 0.01, 10.5, extent), [10.25, 10.75]);
  assert.deepEqual(fitWindow(170, 50, extent), [130, 180]);
  assert.deepEqual(fitWindow(-500, 1e9, extent), extent);
  assert.equal(tickStep(100, 1000), 10);
  assert.equal(tickStep(60, 1800), 5);
});

test('segment geometry is cut at the visible window', () => {
  assert.deepEqual(segmentPercent(2, 4, [0, 10]), {left: 20, width: 20});
  assert.deepEqual(segmentPercent(-5, 5, [0, 10]), {left: 0, width: 50});
  assert.equal(segmentPercent(10, 12, [0, 10]), null, 'a range starting at the view end is not drawn');
  assert.deepEqual(segmentPercent(10, 10, [0, 10]), {left: 100, width: 0}, 'a single mark at the edge is drawn');
  assert.equal(segmentPercent(11, 11, [0, 10]), null);
  assert.throws(() => segmentPercent(3, 2, [0, 10]), /must not precede/);
  assert.throws(() => segmentPercent(1, 2, [5, 5]), /positive span/);
});

test('a picture is magnified under the pointer and never leaves its frame', () => {
  const whole = {scale: 1, offsetX: 0, offsetY: 0};
  const zoomed = zoomPicture(whole, 2, 0.75, 0.2);
  assert.deepEqual(zoomed, {scale: 2, offsetX: -0.75, offsetY: -0.2});
  assert.equal((0.75 - zoomed.offsetX) / zoomed.scale, 0.75);
  assert.deepEqual(zoomPicture(zoomed, 0.01, 0.1, 0.9), whole);
  assert.deepEqual(zoomPicture({scale: 4, offsetX: -3, offsetY: 0}, 2, 0, 1), {scale: 8, offsetX: -6, offsetY: -1});
  assert.deepEqual(panPicture(zoomed, 9, -9), {scale: 2, offsetX: 0, offsetY: -1});
  assert.throws(() => zoomPicture(whole, 0, 0.5, 0.5), /positive and finite/);
});

test('moving a camera changes the shared range before it is saved', () => {
  const project = {sources: [camera(0, 60), camera(-5, 50, 30, 'cam1')], extent: [0, 60], common: [5, 55]};
  const moved = withOffsets(project, [2, -20]);
  assert.deepEqual([moved.extent, moved.common], [[-2, 70], [20, 58]]);
  assert.equal(project.sources[1].offset_sec, -5, 'the saved project is not touched');
});

test('clips that overlap or are not seen by every camera are pointed out', () => {
  const sources = [camera(0, 60, 30), camera(-10, 40, 30, 'cam1')]; // cam1 records from 10 to 50
  const problems = clipProblems({sources, clips: [clip('c', 45, 52), clip('a', 10 - 0.01, 20), clip('b', 19.5, 21), clip('d', 30, 31)]});
  assert.deepEqual([...problems].sort(), [
    ['a', ['b と重なっています']], ['b', ['a と重なっています']], ['c', ['cam1 に映っていない時間があります']]]);
  assert.equal(clipProblems({sources, clips: [clip('a', 10, 20), clip('b', 20, 30)]}).size, 0, 'touching clips do not overlap');
});

test('undo tells what came back', () => {
  const base = {clips: [clip('clip_000', 1, 2), clip('clip_001', 3, 4)], sources: [{offset_sec: 0}, {offset_sec: 1}], match: null};
  const [first, second] = base.clips;
  for (const [after, text, name] of [
    [{...base, clips: [first]}, 'clip_001 がなくなりました', null],
    [{...base, clips: [first, {...second, name: 'rally'}]}, 'clip_001 の名前が rally になりました', 'rally'],
    [{...base, sources: [{offset_sec: 0}, {offset_sec: 2}]}, 'カメラの時差が変わりました', null],
    [{...base, match: {}}, '試合の設定が変わりました', null],
    [{...base, clips: [first, {...second, end_sec: 5}]}, 'clip_001 の区間が変わりました', 'clip_001'],
    [{...base, clips: [first, {...second, score: {winner: 'A'}}]}, 'clip_001 のカウントが変わりました', 'clip_001'],
    [base, '内容は同じです', null],
  ]) assert.deepEqual(changeBetween(base, after), {text, clip: name});
  assert.deepEqual(changeBetween({...base, clips: [first]}, base), {text: 'clip_001 が戻りました', clip: 'clip_001'});
});

test('scoring continues with the next undecided clip in time order', () => {
  const done = {status: 'confirmed'}, filled = {status: 'auto'};
  const clips = [clip('late', 9, 10), clip('done', 5, 6, done), clip('early', 1, 2), clip('filled', 7, 8, filled)];
  assert.equal(nextUndecided(clips, 'done').name, 'filled');
  assert.equal(nextUndecided(clips, 'filled').name, 'late');
  assert.equal(nextUndecided(clips, 'late').name, 'early', 'clips skipped earlier come up again');
  assert.equal(nextUndecided([clip('only', 1, 2)], 'only'), null);
  assert.equal(placeIn(clips, 'filled'), 'filled（3 / 4）');
  assert.deepEqual(['clip_012', 'clip_12a', 'rally'].map(shortName), ['012', 'clip_12a', 'rally']);
});
