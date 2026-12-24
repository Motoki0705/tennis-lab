// Requests that get lost between Windows and WSL. node --test <this file>
import {test, mock, afterEach, beforeEach} from 'node:test';
import assert from 'node:assert/strict';
import {Api, insist} from '../../../../src/tennis_scene/human_annotation/web/static/api.js';

const settle = async () => { for (let i = 0; i < 8; i++) await Promise.resolve(); };
let requests;
beforeEach(() => {
  mock.timers.enable({apis: ['setTimeout']}); requests = [];
  globalThis.fetch = (url, {signal, ...options}) => new Promise((answer, refuse) => {
    requests.push({url, signal, options, answer, refuse});
    signal.addEventListener('abort', () => refuse(signal.reason));
  });
});
afterEach(() => mock.timers.reset());

test('a request without an answer is given up and sent again over another connection', async () => {
  const response = insist('api/project', {headers: {session: 'one'}});
  mock.timers.tick(1999); await settle();
  assert.deepEqual([requests.length, requests[0].signal.aborted], [1, false], 'the server may only be busy');
  mock.timers.tick(1); await settle();
  assert.equal(requests[0].signal.aborted, true, 'its connection is free for other requests again');
  assert.deepEqual([requests[1].url, requests[1].options], [requests[0].url, requests[0].options]);
  requests[1].answer('project');
  assert.equal(await response, 'project');
  mock.timers.tick(60000);
  assert.equal(requests[1].signal.aborted, false, 'the time counts until the answer begins, not until a long one ends');
});

test('a slow server gets more time each time, and is asked until it answers', async () => {
  const response = insist('api/review');
  for (const [index, limit] of [2000, 4000, 8000, 16000, 16000, 16000].entries()) {
    mock.timers.tick(limit - 1); await settle();
    assert.equal(requests.length, index + 1);
    mock.timers.tick(1); await settle();
  }
  requests.at(-1).answer('review'); assert.equal(await response, 'review');
});

test('neither a refused request nor one that is no longer needed is sent again', async () => {
  let lost = 0; const refused = new Api(() => { lost++; }).json('jobs');
  requests[0].refuse(new TypeError('Failed to fetch'));
  await assert.rejects(refused, /サーバーにつながらない/); assert.equal(lost, 1);
  const controller = new AbortController(), left = insist('api/frame/0/1', {signal: controller.signal});
  controller.abort(); await assert.rejects(left, {name: 'AbortError'});
  mock.timers.tick(60000); await settle();
  assert.equal(requests.length, 2);
});

test('a change keeps its name when it is sent again, so that the server carries it out once', async () => {
  const api = new Api(() => assert.fail('the server is there')); api.session = 'server';
  const saved = api.json('edit', {action: 'undo'}), name = request => request.options.headers['X-Annotation-Request'];
  mock.timers.tick(2000); await settle();
  assert.deepEqual(requests[1].options, requests[0].options); assert.match(name(requests[1]), /^[\w-]{20,}$/);
  requests[1].answer({ok: true, json: async () => ({revision: 1})});
  assert.deepEqual(await saved, {revision: 1});
  void api.json('edit', {action: 'undo'});
  assert.notEqual(name(requests[2]), name(requests[0]), 'the same change once more is another one');
});
