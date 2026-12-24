// The paused picture is the exact frame, and races between seeks and playback. node --test <this file>
import {test, mock, afterEach} from 'node:test';
import assert from 'node:assert/strict';
import {CameraView, Playback} from '../../../../src/tennis_scene/human_annotation/web/static/playback.js';

const FPS = 30, settle = async () => { for (let i = 0; i < 6; i++) await Promise.resolve(); };
globalThis.document = {hidden: false};
globalThis.OffscreenCanvas = class {
  getContext() { return {drawImage: video => { this.copyOf = video; }}; }
  transferToImageBitmap() { return {width: 1920, height: 1080, copyOf: this.copyOf}; }
};
globalThis.requestAnimationFrame = callback => { frames.push(callback); return callback; };
globalThis.cancelAnimationFrame = callback => { frames = frames.filter(item => item !== callback); };
let frames = [];

// A <video> whose seeks and pictures arrive when the test says so.
class Video extends EventTarget {
  attributes = {}; calls = []; callbacks = []; seeks = [];
  paused = true; seeking = false; readyState = 4; networkState = 1; playbackRate = 1; muted = false; volume = 1; position = 0; loads = 0;
  play() { this.paused = false; return this.starting ?? Promise.resolve(); }
  pause() { this.paused = true; }
  load() { this.loads++; Object.assign(this, {paused: true, seeking: false, playbackRate: 1, position: 0}); }
  removeAttribute(name) { delete this.attributes[name]; }
  set src(value) { this.attributes.src = value; }
  get src() { return this.attributes.src; }
  get currentTime() { return this.position; }
  set currentTime(value) { this.position = value; this.seeking = true; this.seeks.push(value); }
  requestVideoFrameCallback(callback) { this.callbacks.push(callback); }
  // The browser reports the picture it put on screen, and then ends the seek, in this order.
  report(frame) {
    const waiting = this.callbacks; this.callbacks = [];
    for (const callback of waiting) callback(0, {mediaTime: frame / FPS});
  }
  arrive() { if (this.seeking) { this.seeking = false; this.dispatchEvent(new Event('seeked')); } }
  present(frame) { this.report(frame); this.arrive(); }
}
// A <video> that moves with the time of the test, as Chrome's do on a busy computer. A seek takes a while, and pictures
// without sound run after 70 ms. A clock with sound goes on by 20 ms, in two steps, and then stands still until the
// sound comes out.
class Film extends Video {
  seekMs = 100; soundMs = 300; left = 0; ran = 0; pending = null;
  play() {
    this.ran = 0; this.paused = false; if (this.ended) this.currentTime = 0; // as the standard has it
    return new Promise((resolve, reject) => { this.pending = {resolve, reject}; });
  }
  starve() { Object.assign(this, {readyState: 2, networkState: 2}); }
  feed() { Object.assign(this, {readyState: 4, networkState: 1}); this.dispatchEvent(new Event('canplay')); }
  interrupt() { this.pending?.reject(Object.assign(new Error('The play() request was interrupted'), {name: 'AbortError'})); this.pending = null; }
  pause() { super.pause(); this.interrupt(); }
  load() { super.load(); this.interrupt(); }
  get currentTime() { return super.currentTime; }
  set currentTime(value) { super.currentTime = Math.min(value, 30); this.left = this.seekMs; }
  get ended() { return this.position >= 30; }
  pass(ms) {
    if (this.seeking) { if ((this.left -= ms) <= 0) this.arrive(); return; }
    if (this.paused || this.readyState < 3) return;
    this.pending?.resolve(); this.pending = null;
    const step = !this.muted && (this.ran === 0 || this.ran === 50);
    if (step || this.ran >= (this.muted ? 70 : this.soundMs)) this.position += ms / 1000 * this.playbackRate;
    this.ran += ms;
    if (this.ended) { this.position = 30; this.paused = true; this.dispatchEvent(new Event('ended')); }
  }
}
class Element {
  constructor() { this.dataset = {}; this.hidden = false; this.textContent = ''; this.names = new Set(); }
  get classList() {
    const {names} = this;
    return {contains: name => names.has(name), add: name => names.add(name), remove: name => names.delete(name),
      toggle: (name, on = !names.has(name)) => { if (on) names.add(name); else names.delete(name); return on; }};
  }
  getContext(kind) { assert.equal(kind, 'bitmaprenderer'); return {transferFromImageBitmap: image => { this.image = image; }}; }
}
// A test that failed half-way must not leave a camera waiting for its picture for ever.
let views = [];
afterEach(() => { for (const view of views) view.release(); views = []; mock.timers.reset(); mock.restoreAll(); });
function setup(cameras = 1, offsets = [], Kind = Video) {
  mock.timers.enable({apis: ['setTimeout']}); // time passes when the test says so
  const requests = serveFrames(); frames = [];
  const messages = [], times = [];
  const fail = message => messages.push(message);
  const playback = new Playback({time: (time, playing) => times.push([time, playing]), failed: fail, broken: fail, layout() {}});
  const sources = Array.from({length: cameras}, (_, index) =>
    ({camera_id: `cam${index}`, offset_sec: offsets[index] ?? 0, duration_sec: 30, fps: FPS, frame_count: 900}));
  playback.setViews(sources.map((source, index) => new CameraView(index, source,
    {root: new Element(), video: new Kind(), still: Object.assign(new Element(), {hidden: true}), caption: new Element(), notice: new Element()}, playback.viewHooks())));
  playback.compare = cameras > 1; views = playback.views;
  playback.layout(); playback.load({extent: [-5, 35], sources});
  return {playback, messages, requests, times, views: playback.views, videos: playback.views.map(view => view.video)};
}
// The same, paused on its first frame: every video shows it and the server is ready for small steps.
async function started(...cameras) {
  const all = setup(...cameras);
  for (const video of all.videos) video.present(0);
  mock.timers.tick(200); for (const request of all.requests) request.answer();
  await settle(); all.requests.length = 0; for (const video of all.videos) video.seeks.length = 0;
  return all;
}
// A match with moving pictures. pass() lets the time go on and looks at the cameras every 10 ms, until it has seen enough.
async function screening(offsets = [0]) {
  let now = 1e6; mock.method(performance, 'now', () => now);
  const all = await started(offsets.length, offsets, Film), {playback, videos} = all;
  const pass = async (milliseconds, look = () => {}) => {
    for (const end = now + milliseconds; now < end;) {
      now += 10; mock.timers.tick(10); for (const video of videos) video.pass(10);
      const due = frames; frames = []; for (const callback of due) callback();
      await settle(); if (look() === true) return;
    }
  };
  // how far each camera is ahead of the sound, in seconds
  const ahead = () => videos.map((video, i) => (video.position - offsets[i]) - (playback.master.position - offsets[playback.selected]));
  const together = () => videos.every(video => !video.paused) && ahead().every(gap => Math.abs(gap) < 0.012);
  return {...all, pass, ahead, together};
}
const seekOf = frame => (frame + 0.5) / FPS;
function serveFrames() {
  const requests = [];
  globalThis.fetch = (url, {signal} = {}) => {
    const request = {url, signal}; requests.push(request);
    return new Promise((resolve, reject) => {
      request.image = {width: 1280, height: 720, close() {}};
      request.answer = (decoded = Promise.resolve(request.image)) => resolve({ok: true, blob: async () => decoded});
      request.fail = reject;
      signal?.addEventListener('abort', () => reject(Object.assign(new Error('aborted'), {name: 'AbortError'})));
    });
  };
  globalThis.createImageBitmap = async decoded => decoded;
  return requests;
}

test('a paused picture counts only once the browser reports exactly that frame', () => {
  const {playback, views: [view], videos: [video]} = setup();
  video.present(0);
  assert.equal(view.root.dataset.frame, 0);
  playback.stopAt(100 / FPS);
  assert.equal(video.seeks.at(-1), seekOf(100), 'the middle of the frame, away from its neighbours');
  video.report(99);
  assert.equal(view.root.dataset.frame, 0, 'a neighbouring picture is not labelled as frame 100');
  video.report(100);
  assert.deepEqual([view.root.dataset.frame, view.root.dataset.picture], [100, 'video']);
  assert.match(view.caption.textContent, /0:03\.33 · コマ 100$/);
});

test('while one seek is running only the newest request follows it', () => {
  const {playback, views: [view], videos: [video]} = setup();
  video.present(0); video.seeks.length = 0;
  for (const frame of [100, 200, 300]) playback.stopAt(frame / FPS);
  video.report(100); playback.stopAt(400 / FPS);
  assert.deepEqual(video.seeks, [seekOf(100)], 'seeks never overlap');
  video.arrive();
  assert.deepEqual(video.seeks, [seekOf(100), seekOf(400)]);
  video.present(400);
  assert.equal(view.root.dataset.frame, 400);
});

test('a lost report costs a moment, not the picture', async () => {
  const {playback, requests, messages, views: [view], videos: [video]} = setup();
  video.present(0);
  for (const frame of [100, 200, 300, 400, 500, 600]) {
    playback.stopAt(frame / FPS); video.arrive(); // the seek ends, but no picture is reported
    const before = video.seeks.length;
    mock.timers.tick(300);
    assert.equal(video.seeks.length, before + 1, 'it is asked for again at another point of the frame');
    assert.ok(video.seeks.at(-1) > frame / FPS && video.seeks.at(-1) < seekOf(frame));
    video.present(frame);
    assert.deepEqual([view.root.dataset.frame, view.root.dataset.picture], [frame, 'video']);
  }
  // With a newer request there is no point in repeating the old one.
  playback.stopAt(700 / FPS); playback.stopAt(800 / FPS); video.arrive(); mock.timers.tick(300);
  assert.equal(video.seeks.at(-1), seekOf(800));
  assert.deepEqual([view.fromServer, messages], [false, []]);
});

test('a browser that keeps landing on another frame is replaced by the server, openly', async () => {
  const {playback, requests, messages, views: [view], videos: [video]} = await started();
  for (const [index, frame] of [100, 200, 300].entries()) {
    playback.stopAt(frame / FPS); video.present(frame + 1); mock.timers.tick(300);
    video.present(frame + 1);
    assert.equal(requests.length, index, 'the right picture may still be on its way');
    mock.timers.tick(300);
    assert.equal(requests[index].url, `api/frame/0/${frame}`);
    requests[index].answer(); await settle();
    assert.deepEqual([view.root.dataset.frame, view.root.dataset.picture, view.still.hidden], [frame, 'server', false]);
    assert.match(view.caption.textContent, /サーバーの画像/);
  }
  assert.equal(messages.length, 1); assert.match(messages[0], /cam0 .*サーバーの画像/);
  video.seeks.length = 0; playback.stopAt(3);
  assert.deepEqual(video.seeks, [], 'from now on this camera asks the server directly');
  assert.equal(requests.at(-1).url, 'api/frame/0/90');
});

test('a slow disk shows the server picture meanwhile and is not blamed on the browser', async () => {
  const {playback, requests, messages, views: [view], videos: [video]} = await started();
  for (const frame of [100, 200, 300, 400]) {
    playback.stopAt(frame / FPS); mock.timers.tick(3000);
    requests.at(-1).answer(); await settle();
    assert.deepEqual([view.root.dataset.frame, view.root.dataset.picture], [frame, 'server']);
    video.present(frame);
    assert.deepEqual([view.root.dataset.picture, view.still.hidden], ['video', true], 'the video takes over once it is there');
  }
  // The server may still be busy with the place before when the disk turns out to be slow.
  playback.stopAt(500 / FPS); video.present(500); mock.timers.tick(200);
  playback.stopAt(600 / FPS); mock.timers.tick(2000); await settle(); mock.timers.tick(1000); assert.equal(requests.at(-1).url, 'api/frame/0/500');
  requests.at(-1).answer(); await settle(); assert.equal(requests.at(-1).url, 'api/frame/0/600');
  video.present(600);
  assert.deepEqual(messages, []); assert.equal(view.fromServer, false);
});

// A connection may get lost between Windows and WSL (see api.js). The browser would wait for it for
// half a minute; a video needs data when it says so in these two properties.
const HUNGRY = {readyState: 1, networkState: 2}, FED = {readyState: 4, networkState: 1};
const wait = milliseconds => { for (let ms = 0; ms < milliseconds; ms += 100) mock.timers.tick(100); };
test('a paused video that gets no data is loaded again, and the server shows the picture meanwhile', async () => {
  const {playback, requests, messages, views: [view], videos: [video, other]} = await started(2);
  playback.stopAt(100 / FPS); other.present(100); Object.assign(video, HUNGRY);
  wait(1000); assert.equal(video.loads, 0, 'it may only be slow');
  wait(1000);
  assert.deepEqual([video.loads, other.loads, video.seeks.at(-1)], [1, 0, seekOf(100)]);
  const {url, answer} = requests.at(-1); assert.equal(url, 'api/frame/0/100');
  answer(); await settle();
  assert.deepEqual([view.root.dataset.frame, view.root.dataset.picture], [100, 'server']);
  Object.assign(video, FED).present(100);
  assert.deepEqual([view.root.dataset.frame, view.root.dataset.picture, messages], [100, 'video', []]);
});

test('a playing match goes on by itself after a connection got lost', async () => {
  for (const lost of [0, 1]) {
    const {playback, messages, videos, pass, together} = await screening([0, 2]);
    playback.setRate(2); void playback.play(); await pass(1000); assert.ok(together());
    const before = videos[0].position;
    videos[lost].starve(); await pass(2300);
    assert.deepEqual(videos.map(({loads}) => loads), lost ? [0, 1] : [1, 0]);
    const passed = videos[0].position - before;
    if (lost) assert.ok(passed > 4.5, 'nobody waits for a camera that is only looked at'); else assert.ok(passed < 0.1);
    videos[lost].feed(); await pass(1500);
    assert.ok(together() && playback.playing); assert.deepEqual(videos.map(video => video.playbackRate), [2, 2]);
    assert.deepEqual(messages, []);
    playback.pause(); mock.timers.reset(); mock.restoreAll();
  }
});

// The relay loses connections that are made at the same moment more often.
test('cameras whose connections got lost together are not loaded again at the same moment', async () => {
  const {playback, videos} = await started(4); playback.stopAt(100 / FPS);
  for (const video of videos) Object.assign(video, HUNGRY);
  const loaded = videos.map(() => null);
  for (let ms = 0; ms < 3000; ms += 10) { mock.timers.tick(10); videos.forEach((video, i) => { if (video.loads && loaded[i] === null) loaded[i] = ms; }); }
  assert.equal(new Set(loaded).size, 4, String(loaded)); assert.ok(loaded.every(ms => ms !== null && ms <= 2600), String(loaded));
});

test('a video that gets its data slowly, or does not need any, is left alone', async () => {
  const {playback, videos: [video]} = await started();
  wait(5000); // everything it needs is there
  playback.stopAt(100 / FPS); Object.assign(video, HUNGRY);
  for (let i = 0; i < 20; i++) { mock.timers.tick(700); video.dispatchEvent(new Event('progress')); }
  document.hidden = true; wait(5000); document.hidden = false; // nothing is loaded for a hidden page
  assert.equal(video.loads, 0);
  const loaded = []; // a busy disk gets more time each time
  for (let ms = 0; ms < 60000; ms += 10) { mock.timers.tick(10); if (video.loads > loaded.length) loaded.push(ms); }
  const pauses = loaded.slice(1).map((ms, i) => ms - loaded[i]);
  assert.deepEqual([pauses.slice(0, 3), pauses.at(-1)], [[1500, 2250, 3380], 10000]);
});

// The browser decodes from the last key frame for every seek; the server has the neighbours at hand.
test('a small step shows the server\'s picture first, and the video follows after a rest', async () => {
  const {playback, requests, messages, views: [view], videos: [video]} = await started();
  for (const frame of [1, 2, 12]) {
    mock.timers.tick(300); playback.stopAt(frame / FPS);
    assert.equal(requests.at(-1).url, `api/frame/0/${frame}`);
    requests.at(-1).answer(); await settle();
    assert.deepEqual([view.root.dataset.frame, view.root.dataset.picture, view.still.hidden], [frame, 'server', false]);
    assert.match(view.caption.textContent, new RegExp(`コマ ${frame}$`), 'nothing is wrong with the browser');
  }
  assert.deepEqual(video.seeks, [], 'the video is left alone while the person is stepping');
  mock.timers.tick(400);
  assert.deepEqual([video.seeks, view.still.hidden], [[seekOf(12)], false], 'the picture stays until the video has the same one');
  // Stepping on does not wait for the video, which then follows only once.
  playback.stopAt(13 / FPS); requests.at(-1).answer(); await settle();
  assert.equal(view.root.dataset.frame, 13);
  video.present(12); assert.deepEqual([view.root.dataset.frame, video.seeks.length], [13, 1]);
  mock.timers.tick(400); video.present(13);
  assert.deepEqual([view.root.dataset.frame, view.root.dataset.picture, view.still.hidden], [13, 'video', true]);
  assert.deepEqual([video.seeks, messages], [[seekOf(12), seekOf(13)], []]);
});

test('a far jump is left to the video, and the server gets ready while its picture stays', async () => {
  const {playback, messages, requests, views: [view], videos: [video]} = await started();
  for (const frame of [100, 200]) {
    playback.stopAt(frame / FPS); assert.equal(video.seeks.at(-1), seekOf(frame));
    video.present(frame); mock.timers.tick(150);
  }
  assert.equal(requests.length, 0, 'not while the person is only passing by');
  mock.timers.tick(50); requests[0].answer(); await settle();
  assert.deepEqual([view.root.dataset.frame, view.root.dataset.picture, view.still.hidden], [200, 'video', true], 'nothing changes on screen');
  playback.stopAt(201 / FPS); requests[1].answer(); await settle(); mock.timers.tick(400); video.present(201); mock.timers.tick(1000);
  // Playing leaves the server behind, so it gets ready again where the match stops.
  await playback.play(); await settle(); video.position = 10; video.report(300); playback.pause(); mock.timers.tick(200);
  requests.at(-1).answer(); await settle();
  assert.deepEqual([view.root.dataset.frame, view.root.dataset.picture, view.still.hidden], [300, 'video', true]);
  assert.deepEqual([requests.map(({url}) => url), messages], [[200, 201, 300].map(frame => `api/frame/0/${frame}`), []], 'once for each place');
});

test('the server gets one request at a time, and an older picture never comes back', async () => {
  const {playback, requests, views: [view], videos: [video]} = await started();
  for (const frame of [100, 200, 300]) { playback.stopAt(frame / FPS); video.present(frame); mock.timers.tick(200); }
  assert.equal(requests.length, 1, 'the server is still busy with the first place');
  playback.stopAt(400 / FPS); requests[0].answer(); await settle();
  assert.deepEqual([view.root.dataset.frame, view.still.hidden, requests.length], [300, true, 1], 'the video is on its way to 400');
  video.present(400); mock.timers.tick(200); playback.stopAt(500 / FPS); video.present(500); mock.timers.tick(200);
  requests[1].answer(); await settle(); mock.timers.tick(200);
  assert.deepEqual([view.root.dataset.frame, view.root.dataset.picture], [500, 'video']);
  assert.deepEqual(requests.map(({url}) => url), [100, 400, 500].map(frame => `api/frame/0/${frame}`), 'the newest place follows');
});

test('a small step the server does not answer soon is looked for by the video as well', async () => {
  const {playback, requests, views: [view], videos: [video]} = await started();
  playback.stopAt(1 / FPS); mock.timers.tick(399);
  assert.deepEqual(video.seeks, [], 'both of them decoding at once would take longer');
  mock.timers.tick(1); assert.deepEqual(video.seeks, [seekOf(1)]);
  video.present(1); requests.at(-1).answer(); await settle();
  assert.deepEqual([view.root.dataset.frame, view.root.dataset.picture, view.still.hidden], [1, 'video', true]);
  // An answer for a frame that was only passed by does not count for the one wanted now.
  playback.stopAt(2 / FPS); playback.stopAt(3 / FPS); requests.at(-1).answer(); await settle();
  assert.deepEqual([view.root.dataset.frame, requests.at(-1).url], [2, 'api/frame/0/3']);
  mock.timers.tick(400); assert.equal(video.seeks.at(-1), seekOf(3));
});

test('until the server is ready the video takes the small steps, while the server is asked along', async () => {
  const {playback, requests, views: [view], videos: [video]} = await started();
  playback.stopAt(100 / FPS); video.present(100); playback.stopAt(101 / FPS);
  assert.deepEqual([video.seeks.at(-1), requests.map(({url}) => url)], [seekOf(101), ['api/frame/0/101']]);
  video.present(101); playback.stopAt(102 / FPS);
  assert.deepEqual([view.root.dataset.frame, view.root.dataset.picture, video.seeks.at(-1), requests.length], [101, 'video', seekOf(102), 1]);
  // The answer is late for its own frame, but shows that the server has got there.
  requests[0].answer(); await settle();
  assert.deepEqual([view.root.dataset.frame, requests.at(-1).url], [101, 'api/frame/0/102']);
  video.present(102); requests[1].answer(); await settle(); video.seeks.length = 0;
  playback.stopAt(103 / FPS); requests.at(-1).answer(); await settle();
  assert.deepEqual([view.root.dataset.frame, view.root.dataset.picture, video.seeks], [103, 'server', []], 'from now on it is enough');
});

test('a number appears together with the picture of the server, not before it', async () => {
  const {playback, requests, messages, views: [view]} = await started();
  playback.stopAt(1 / FPS);
  const {image, answer} = requests.at(-1); let decoded;
  answer(new Promise(resolve => { decoded = resolve; })); await settle();
  assert.deepEqual([view.root.dataset.frame, view.still.hidden], [0, true], 'the picture is there, but not decoded yet');
  decoded(image); await settle();
  assert.deepEqual([view.root.dataset.frame, view.still.hidden, view.still.image === image, view.still.width], [1, false, true, 1280]);
  playback.stopAt(2 / FPS); requests.at(-1).answer(Promise.reject(new Error('damaged'))); await settle();
  assert.equal(view.root.dataset.frame, 1); assert.match(messages[0], /cam0 の停止画像を読めません（damaged）/);
});

test('stepping back to the picture of the video needs neither the server nor a seek', async () => {
  const {playback, requests, views: [view], videos: [video]} = await started();
  playback.stopAt(1 / FPS); playback.stopAt(0); requests[0].answer(); await settle();
  assert.deepEqual([requests.length, video.seeks], [1, []], 'only the step itself asked');
  assert.deepEqual([view.root.dataset.frame, view.root.dataset.picture, view.still.hidden], [0, 'video', true]);
});

test('playing right after a small step never shows the picture from before it', async () => {
  const {playback, requests, views: [view], videos: [video]} = await started();
  for (const steps of [[1], [3, 4]]) {
    for (const frame of steps) { playback.stopAt(frame / FPS); requests.at(-1).answer(); await settle(); }
    void playback.play(); await settle();
    assert.equal(video.seeks.at(-1), steps.at(-1) / FPS, 'the video was still at the earlier picture');
    assert.equal(view.still.hidden, false, 'which the stepped picture covers meanwhile');
    video.present(steps.at(-1));
    assert.equal(view.still.hidden, true);
    playback.pause();
  }
  playback.stopAt(6 / FPS); void playback.play(); requests.at(-1).answer(); await settle();
  assert.equal(view.still.hidden, true, 'a picture that was still on its way must not cover the playback');
});

for (const [where, frame] of [['where the server is ready', 10], ['where it is not', 60]]) test(`a last picture that arrives late does not undo a step made meanwhile, ${where}`, async () => {
  const {playback, times, videos: [video]} = await started();
  await playback.play(); await settle();
  video.position = frame / FPS; video.report(frame); playback.pause();
  playback.stopAt(playback.time + 1 / FPS); video.report(frame + 2);
  assert.deepEqual(times.at(-1), [(frame + 1) / FPS, false]);
});

test('a last picture that arrives late does not leave another camera under a wrong number', async () => {
  const {playback, requests, times, views: [, view], videos} = await started(2);
  await playback.play(); await settle();
  for (const video of videos) { video.position = 2; video.report(60); }
  playback.pause(); videos[1].report(61);
  assert.deepEqual([requests.at(-1).url, times.at(-1)], ['api/frame/1/60', [2, false]], 'the selected camera keeps the time');
  requests.at(-1).answer(); await settle();
  assert.deepEqual([view.root.dataset.frame, view.still.hidden], [60, false]);
  mock.timers.tick(400); videos[1].present(60);
  assert.deepEqual([videos[1].seeks.at(-1), view.root.dataset.picture], [seekOf(60), 'video']);
});

test('outside a recording there is a message instead of the nearest picture', () => {
  const {playback, views: [view], videos: [video]} = setup();
  video.present(0); video.seeks.length = 0;
  playback.stopAt(-1);
  assert.ok(view.root.classList.contains('outside'));
  assert.match(view.notice.textContent, /映像はありません/);
  assert.deepEqual([video.seeks.length, view.root.dataset.frame, view.caption.textContent], [0, undefined, '']);
  playback.stopAt(0);
  assert.ok(!view.root.classList.contains('outside'));
});

test('the picture on screen defines the time at which playback stops', async () => {
  const {playback, times, views: [view], videos: [video]} = setup(1, [2]); // local = shared + 2
  video.present(60);
  await playback.play(); await settle();
  assert.equal(video.seeks.length, 1, 'playing on from the paused picture needs no seek');
  video.position = 3.72; video.present(111);
  playback.pause();
  assert.deepEqual(times.at(-1), [111 / FPS - 2, false]);
  assert.equal(view.root.dataset.frame, 111);
  // The last picture may reach the screen only after the pause.
  video.present(111);
  await playback.play(); await settle();
  video.position = 3.80; playback.pause(); video.present(113);
  assert.deepEqual(times.at(-1), [113 / FPS - 2, false]);
  assert.equal(view.root.dataset.frame, 113);
});

test('a clip ends on its last own picture and can start over', async () => {
  const {playback, times, videos: [video]} = setup();
  video.present(0);
  playback.playRange(2, 3); await settle();
  assert.equal(video.seeks.at(-1), 2);
  video.present(60); await settle(); video.position = 2.95; frames.at(-1)();
  assert.equal(playback.playing, true);
  video.position = 2.99; frames.at(-1)();
  assert.equal(playback.playing, false);
  assert.equal(times.at(-1)[0], 3 - 1 / FPS, 'the end time itself belongs to the next picture');
  video.present(89);
  playback.playRange(2, 3, true); await settle(); video.present(60); await settle();
  video.position = 2.99; frames.at(-1)();
  assert.equal(playback.playing, true); assert.equal(video.seeks.at(-1), 2);
  playback.seek(10);
  assert.equal(playback.range, null, 'leaving the clip ends the repetition');
});

test('a rejected start of an earlier playback does not stop the new one', async () => {
  const {playback, messages, videos: [video]} = setup();
  video.present(0);
  let reject; video.starting = new Promise((_, no) => { reject = no; });
  const first = playback.play();
  playback.pause(); video.starting = Promise.resolve();
  await playback.play();
  reject(new Error('interrupted by pause')); await first;
  assert.equal(playback.playing, true); assert.deepEqual(messages, []);
});

test('a rejected start of an earlier follower does not stop the new playback', async () => {
  const {playback, messages, videos, pass, together} = await screening([0, 0]);
  void playback.play(); await pass(1000, () => videos[1].pending !== null);
  playback.pause(); void playback.play(); await pass(1000);
  assert.ok(playback.playing && together()); assert.deepEqual(messages, []);
});

test('a failure of the current playback is reported', async () => {
  const {playback, messages, videos: [video]} = setup();
  video.present(0); video.starting = Promise.reject(new Error('codec unavailable'));
  await playback.play();
  assert.equal(playback.playing, false); assert.match(messages[0], /codec unavailable/);
  playback.stopAt(-2); await playback.play();
  assert.equal(playback.playing, false); assert.match(messages[1], /この時刻の映像がありません/);
});

test('a video the browser cannot decode is replaced by server pictures', async () => {
  const {playback, requests, messages, views: [view], videos: [video]} = await started();
  await playback.play(); video.dispatchEvent(new Event('error'));
  assert.equal(playback.playing, false); assert.match(messages[0], /cam0 の動画をこのブラウザで再生できません/);
  playback.stopAt(2); for (const request of requests) { request.answer(); await settle(); } // also those that follow
  assert.deepEqual([requests.at(-1).url, view.root.dataset.frame, view.root.dataset.picture], ['api/frame/0/60', 60, 'server']);
  assert.match(view.caption.textContent, /サーバーの画像/);
  video.readyState = 0; video.starting = Promise.reject(new Error('no supported source')); playback.play(); mock.timers.tick(100); await settle();
  assert.equal(playback.playing, false, 'it does not wait for ever'); assert.match(messages.at(-1), /no supported source/);
});

test('only cameras on screen are streamed, and switching never blanks the screen', () => {
  const {playback, requests, views, videos} = setup(3);
  const streamed = () => videos.map(video => video.src ?? null);
  assert.deepEqual(streamed(), ['api/media/0', 'api/media/1', 'api/media/2']);
  videos.forEach(video => video.present(0));
  playback.setCompare(false);
  assert.deepEqual(streamed(), ['api/media/0', null, null]);
  assert.deepEqual([videos[1].loads, views[1].root.hidden], [1, true], 'the decoder is freed, not only hidden');
  playback.select(2);
  assert.deepEqual(streamed(), ['api/media/0', null, 'api/media/2']);
  assert.ok(views[0].root.classList.contains('previous') && !views[0].root.hidden, 'the old picture stays');
  videos[2].present(0);
  assert.deepEqual([streamed(), views[0].root.hidden], [[null, null, 'api/media/2'], true]);
  assert.deepEqual(videos.map(video => video.muted), [true, true, false], 'only the selected camera is heard');
});

test('a camera that is left stops asking the server, and starts afresh when it is shown again', async () => {
  const {playback, requests, messages, views, videos} = await started(2);
  views[1].fromServer = true;
  playback.stopAt(5);
  const left = requests.at(-1); assert.equal(left.url, 'api/frame/1/150');
  videos[0].present(150); assert.equal(left.signal.aborted, false); playback.setCompare(false);
  assert.equal(left.signal.aborted, true);
  await settle();
  assert.deepEqual(messages, []); assert.equal(views[1].still.hidden, true);
  const {loads} = videos[1]; Object.assign(videos[1], HUNGRY); wait(5000);
  assert.equal(videos[1].loads, loads); Object.assign(videos[1], FED);
  playback.stopAt(0); videos[0].present(0); requests.length = videos[1].seeks.length = 0; playback.setCompare(true);
  assert.deepEqual([videos[1].seeks, requests], [[seekOf(0)], []], 'the server may have been elsewhere since');
});

test('only a playing video reads far ahead, so that a paused one leaves the connections to the pictures', async () => {
  const {playback, videos: [video]} = await started();
  assert.equal(video.preload, 'metadata');
  await playback.play(); assert.equal(video.preload, 'auto');
  playback.pause(); assert.equal(video.preload, 'metadata');
});

test('playing leaves the connections to the videos, even if the server is still getting ready', async () => {
  const {playback, requests, messages, videos} = await started(2);
  playback.stopAt(10); for (const video of videos) video.present(300); mock.timers.tick(200);
  assert.equal(requests.length, 2, 'for small steps from here');
  void playback.play(); await settle();
  assert.deepEqual(requests.map(({signal}) => signal.aborted), [true, true]);
  playback.stopAt(12); for (const video of videos) video.present(360); mock.timers.tick(200);
  assert.equal(requests.length, 4, 'and it gets ready again where the match stops');
  assert.deepEqual([requests[2].signal.aborted, messages], [false, []]);
});

test('after every start and skip the pictures of all cameras run with the sound', async () => {
  const {playback, videos, pass, ahead, together} = await screening([0, 1, 2, 3]);
  videos.forEach((video, i) => { video.seekMs = 100 + 25 * i; });
  for (const soundMs of [60, 300, 500]) {
    videos[0].soundMs = soundMs; void playback.play(); // every camera shows the place already
    await pass(1500, () => { assert.ok(ahead().every(gap => gap < 0.001 && gap > -0.12), `not with the sound: ${ahead()}`); });
    assert.ok(together()); playback.pause(); await pass(100);
  }
  void playback.play(); await pass(1500);
  for (const soundMs of [60, 300, 500]) {
    videos[0].soundMs = soundMs;
    for (const to of [10, 5, 20]) {
      playback.seek(to); let begin = null, worst = 0, soon = 0;
      await pass(1500, () => {
        if (begin === null && !videos[0].paused) begin = playback.time;
        const apart = Math.max(...ahead().map(Math.abs)); worst = Math.max(worst, apart);
        if (videos[0].position > to + 0.15) soon = Math.max(soon, apart); // the sound runs for 0.13 s
      });
      assert.equal(begin, to, 'nothing is left out');
      assert.ok(worst <= 0.101 && soon < 1 / FPS, `${worst} s from the sound that starts after ${soundMs} ms, soon ${soon} s`);
      assert.ok(together(), `not together: ${ahead()}`);
    }
  }
});

test('a slow camera joins the others, which do not wait for it', async () => {
  const {playback, videos, pass, ahead, together} = await screening([0, 0]);
  void playback.play(); await pass(1000);
  videos[1].seekMs = 900; playback.seek(10);
  await pass(190); assert.equal(videos[0].paused, true, 'a moment, as it is nicer to start together');
  await pass(20); assert.equal(videos[0].paused, false);
  await pass(4000, () => assert.ok(videos[1].paused || videos[1].seeking || Math.abs(ahead()[1]) <= 0.4));
  assert.ok(together(), String(ahead()));
  assert.ok(videos[1].seeks.length < 5, 'it aims far enough ahead to get there in time');
});

test('the others wait while the sound has to wait for data', async () => {
  const {playback, videos, messages, pass, ahead, together} = await screening([0, 0]);
  void playback.play(); await pass(1000); const seeks = videos[1].seeks.length;
  videos[0].starve(); await pass(10); await pass(800, () => assert.ok(videos[1].paused && Math.abs(ahead()[1]) < 1 / FPS));
  videos[0].feed(); await pass(1000);
  assert.ok(together()); assert.equal(videos[1].seeks.length, seeks, 'nothing has to be looked for again');
  assert.deepEqual(messages, []);
});

test('of several quick skips only the last place is looked for', async () => {
  const {playback, videos, pass, together} = await screening([0, 1]);
  void playback.play(); await pass(1000); for (const video of videos) video.seeks.length = 0;
  for (const to of [10, 11, 12, 13]) { playback.seek(to); await pass(30); }
  await pass(1000); assert.ok(together());
  assert.deepEqual(videos.map(video => video.seeks), [[10, 13], [11.1, 14.1]]);
});

// The browser's queue of sound gets longer on a busy computer, and only a new start of every video that was heard ends it.
test('when the sound starts later and later, the videos that were heard are loaded again', async () => {
  const {playback, videos, views, requests, pass, together} = await screening([0, 0, 0]);
  const queue = new Set(); // the videos that were heard share one queue, and it is given up with the last of them
  for (const video of videos) {
    video.soundMs = 60;
    video.play = () => { if (!video.muted) queue.add(video); return Film.prototype.play.call(video); };
    video.load = () => {
      Film.prototype.load.call(video);
      if (queue.delete(video) && queue.size === 0) for (const other of videos) other.soundMs = 60;
    };
  }
  void playback.play(); await pass(1000); playback.select(1); await pass(1000); // the second one is heard now
  let slowest = 0;
  for (let skip = 0; skip < 12; skip++) {
    for (const video of videos) video.soundMs += 50;
    const {loads} = videos[1]; playback.seek(5 + skip);
    if (videos[1].loads > loads) {
      assert.deepEqual([views[1].still.hidden, views[1].still.image.copyOf], [false, videos[1]], 'the picture stays on screen');
      assert.equal(views[1].root.dataset.frame, undefined, 'without a number, as it may be newer than the last one reported');
    }
    slowest = Math.max(slowest, videos[1].soundMs); await pass(1000); assert.ok(together());
    assert.equal(views[1].still.hidden, true);
  }
  assert.ok(slowest <= 60 + 200 + 2 * 50, `the sound was ${slowest} ms late`);
  // The same where the match stops, and there the number has to be that of the picture.
  playback.seek(20); await pass(1000); videos[1].soundMs = 500; playback.seek(21); await pass(1000);
  const {loads} = videos[1]; videos[1].report(Math.round(videos[1].position * FPS)); playback.pause();
  assert.deepEqual([videos[1].loads, views[1].still.hidden, views[1].root.dataset.frame], [loads + 1, false, undefined]);
  const frame = Math.round(playback.time * FPS); videos[1].present(frame);
  assert.deepEqual([views[1].still.hidden, views[1].root.dataset.frame, views[1].root.dataset.picture], [true, frame, 'video']);
  assert.deepEqual(videos.map(({loads}) => loads), [1, 3, 0], 'only what is in the queue is loaded again');
  assert.deepEqual(requests, [], 'the server is not bothered');
});

test('a match without sound is never loaded again', async () => {
  const {playback, videos, pass} = await screening([0]); playback.setSound(true, 0.7);
  void playback.play(); await pass(500); playback.setSound(false, 0.7); videos[0].soundMs = 400;
  for (const to of [5, 10, 15]) { playback.seek(to); await pass(1000); }
  assert.equal(videos[0].loads, 0, 'its quick starts are no measure for those with sound');
});

test('a camera that has to wait again right after its start does not end the playback', async () => {
  const {playback, videos, messages, pass, together} = await screening([0, 0]);
  void playback.play();
  await pass(1000, () => videos[1].pending !== null); assert.notEqual(videos[1].pending, null);
  for (const video of videos) video.starve(); // both of them need data at this very moment
  await pass(500); assert.equal(videos[1].paused, true);
  for (const video of videos) video.feed(); await pass(1000);
  assert.ok(playback.playing && together()); assert.deepEqual(messages, []);
});

test('a camera joins at the right place, however long ago its last jump was', async () => {
  const {playback, videos: [, video], pass, together} = await screening([0, -3]); // it starts recording 3 s later
  for (const played of [false, true]) {
    if (played) { playback.stopAt(5); void playback.play(); await pass(500); playback.seek(8); await pass(500); playback.pause(); await pass(5000); }
    playback.stopAt(10); playback.stopAt(1); await pass(500); // on the way to a picture when there is none any more
    void playback.play(); video.seeks.length = 0; await pass(4000);
    assert.ok(together()); assert.ok(video.seeks.length && video.seeks.every(to => to >= 0 && to < 1), String(video.seeks));
    playback.pause();
  }
});

test('a camera whose recording ends first keeps its last picture', async () => {
  const {playback, views, videos: [, video], pass} = await screening([0, 3]);
  playback.stopAt(20); await pass(500); void playback.play(); await pass(500);
  for (const to of [26, 26.93]) { // the second place is so near the end that waiting ahead of it means waiting at the end
    playback.seek(to); await pass(1500, () => { assert.ok(video.position > 28.9, `at ${video.position}`); });
    assert.deepEqual([playback.playing, views[1].root.classList.contains('outside')], [true, true]);
  }
});

test('following cameras close small gaps smoothly and jump over large ones', async () => {
  const {playback, views, videos} = setup(2, [0, 1]);
  videos[0].present(0); videos[1].present(30);
  await playback.play(); await settle(); videos[1].paused = false; views[1].prepared = false;
  const follow = position => { videos[1].position = position; videos[1].seeking = false; playback.follow(views[1]); };
  videos[0].position = playback.time = 10; videos[1].seeks.length = 0;
  follow(10.95); assert.ok(Math.abs(videos[1].playbackRate - 1.4) < 1e-9, 'behind: faster');
  follow(11.05); assert.ok(Math.abs(videos[1].playbackRate - 0.6) < 1e-9, 'ahead: slower');
  follow(10.7); assert.equal(videos[1].playbackRate, 1.5); follow(11.3); assert.equal(videos[1].playbackRate, 0.5);
  follow(11.004); assert.equal(videos[1].playbackRate, 1);
  assert.deepEqual(videos[1].seeks, []);
  follow(12); assert.deepEqual([videos[1].seeks, videos[1].paused], [[11.1], true], 'a little ahead, to be ready in time');
  playback.time = 29.5; playback.follow(views[1]);
  assert.ok(videos[1].paused && views[1].root.classList.contains('outside'), 'its recording has ended');
});
