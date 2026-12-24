// What the page says about the videos that were already made. node --test <this file>
import {test, mock, afterEach, beforeEach} from 'node:test';
import assert from 'node:assert/strict';
import {ExportPanel, Jobs, Videos} from '../../../../src/tennis_scene/human_annotation/web/static/exporting.js';

const settle = async () => { for (let i = 0; i < 8; i++) await Promise.resolve(); };
const wait = async ms => { mock.timers.tick(ms); await settle(); };
beforeEach(() => mock.timers.enable({apis: ['setTimeout']}));
afterEach(() => mock.timers.reset());

const clip = (name, start_sec) => ({name, start_sec, end_sec: start_sec + 5});
function page(clips, offsets = [0, 1.5]) {
  const requests = [], app = {
    requests, drawn: 0, refresh() { ++this.drawn; },
    project: {revision: 1, clips, sources: offsets.map(offset_sec => ({offset_sec}))},
    edit(change) { this.project = {...this.project, revision: this.project.revision + 1, ...change}; this.videos.recheck(); },
    api: {json: path => { const {clips} = app.project; return new Promise((resolve, refuse) => requests.push({path, refuse,
      answer: async (...states) => { resolve({clips: clips.map((item, index) => ({...item, state: states[index]}))}); await settle(); }})); }},
    states() { return this.project.clips.map(item => this.videos.of(item)?.state ?? null); },
  };
  app.videos = new Videos(app);
  return app;
}

test('nothing is said about the videos before they have been compared', async () => {
  const app = page([clip('a', 0), clip('b', 10)]);
  app.videos.recheck(0); await wait(0);
  assert.deepEqual([app.videos.done, app.states()], [null, [null, null]], 'a busy disk is no reason to call them missing');
  await app.requests[0].answer('exported', 'unexported');
  assert.deepEqual([app.videos.done, app.states(), app.drawn], [1, ['exported', 'unexported'], 1]);
  assert.equal(page([]).videos.done, 0, 'without clips there is nothing to wait for');
});

test('a video counts only for the range and the offsets it was compared with', async () => {
  const app = page([clip('a', 0), clip('b', 10)]), [a, b] = app.project.clips, {sources} = app.project;
  app.videos.recheck(0); await wait(0); await app.requests[0].answer('exported', 'exported');
  for (const changed of [{...a, start_sec: 1}, {...a, end_sec: 4}]) {
    app.edit({clips: [changed, b]});
    assert.deepEqual([app.states(), app.videos.done], [[null, 'exported'], 1], 'the other clip stays known');
  }
  app.edit({clips: [a, b]}); assert.deepEqual(app.states(), ['exported', 'exported'], 'undone');
  app.edit({sources: [sources[0], {offset_sec: 1.6}]}); assert.deepEqual(app.states(), [null, null]);
  await wait(1200); app.edit({sources}); // while the videos are compared with the offsets from before
  await app.requests[1].answer('conflict', 'conflict'); assert.deepEqual(app.states(), [null, null]);
});

test('one comparison runs at a time, and a late one still counts for the clips that stayed the same', async () => {
  const app = page([clip('a', 0), clip('b', 10)]), [, b] = app.project.clips;
  app.videos.recheck(0); await wait(0);
  app.edit({clips: [clip('a', 1), b, clip('c', 20)]}); await wait(1200);
  app.edit({clips: [clip('a', 2), b, clip('c', 20)]}); await wait(60000);
  assert.deepEqual(app.requests.map(({path}) => path), ['review?revision=1'], 'more of them would only slow the disk down');
  await app.requests[0].answer('exported', 'exported');
  assert.deepEqual(app.states(), [null, 'exported', null]);
  await wait(0); assert.equal(app.requests[1].path, 'review?revision=3');
  await app.requests[1].answer('conflict', 'exported', 'unexported');
  assert.deepEqual(app.states(), ['conflict', 'exported', 'unexported']);
  await wait(60000); assert.equal(app.requests.length, 2);
});

test('a comparison overtaken by another change is made again after it', async () => {
  const app = page([clip('a', 0)]);
  app.videos.recheck(0); await wait(0);
  app.requests[0].refuse(Object.assign(new Error('revision'), {status: 409})); await settle();
  for (let presses = 0; presses < 3; presses++) { app.edit({}); await wait(1199); }
  assert.equal(app.requests.length, 1, 'the keys of one correction are not compared one by one');
  await wait(1);
  await app.requests[1].answer('exported');
  assert.equal(app.videos.done, 1);
});

test('every finished clip shows up while the others are still being made', async () => {
  const jobs = [], compared = [], app = {
    api: {json: async () => jobs.shift()}, jobChanged: () => {}, videos: {recheck: delay => compared.push(delay)},
  }, runner = new Jobs(app);
  runner.job = {kind: 'export', status: 'running', completed: 0};
  for (const completed of [0, 1, 1, 2]) jobs.push({kind: 'export', status: completed < 2 ? 'running' : 'done', completed});
  const counts = []; while (jobs.length) { await runner.poll(); counts.push(compared.length); }
  assert.deepEqual([counts, compared], [[0, 1, 1, 2], [0, 0]]);
  jobs.push({kind: 'sync', status: 'running', completed: 0}); await runner.poll();
  assert.equal(compared.length, 2, 'finding offsets makes no video');
});

test('the page says why the videos take so long', () => {
  const elements = {}, jobs = {running: true, remaining: null, job: {kind: 'export', status: 'running', message: '準備中'}};
  globalThis.document = {getElementById: id => elements[id] ??= {addEventListener() {}}};
  const panel = new ExportPanel({jobs, project: {clips: []}, problems: new Map(), videos: {done: 0, of: () => null}});
  const shown = note => {
    jobs.job = {...jobs.job, note}; panel.render();
    return elements['job-note'].hidden ? null : elements['job-note'].textContent;
  };
  assert.deepEqual([undefined, 'CPU で書き出しています', ''].map(shown), [null, 'CPU で書き出しています', null]);
});
