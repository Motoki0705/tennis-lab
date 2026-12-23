// The paused picture is the exact frame, and races between seeks and playback. node --test <this file>
import {test, mock, afterEach} from 'node:test';
import assert from 'node:assert/strict';
import {CameraView, Playback} from '../../../../src/tennis_scene/human_annotation/web/static/playback.js';

const FPS = 30, settle = async () => { for (let i = 0; i < 6; i++) await Promise.resolve(); };
globalThis.document = {hidden: false};
globalThis.cancelAnimationFrame = () => {};
globalThis.requestAnimationFrame = callback => { frames.push(callback); return frames.length; };
let frames = [];

// A <video> whose seeks and pictures arrive when the test says so.
class Video extends EventTarget {
  attributes = {}; calls = []; callbacks = []; seeks = [];
  paused = true; seeking = false; readyState = 4; playbackRate = 1; muted = false; volume = 1; position = 0; loads = 0;
  play() { this.paused = false; return this.starting ?? Promise.resolve(); }
  pause() { this.paused = true; }
  load() { this.loads++; }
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
afterEach(() => { for (const view of views) view.release(); views = []; mock.timers.reset(); });
function setup(cameras = 1, offsets = []) {
  mock.timers.enable({apis: ['setTimeout']}); // time passes when the test says so
  const requests = serveFrames(); frames = [];
  const messages = [], times = [];
  const fail = message => messages.push(message);
  const playback = new Playback({time: (time, playing) => times.push([time, playing]), failed: fail, broken: fail, layout() {}});
  const sources = Array.from({length: cameras}, (_, index) =>
    ({camera_id: `cam${index}`, offset_sec: offsets[index] ?? 0, duration_sec: 30, fps: FPS, frame_count: 900}));
  playback.setViews(sources.map((source, index) => new CameraView(index, source,
    {root: new Element(), video: new Video(), still: Object.assign(new Element(), {hidden: true}), caption: new Element(), notice: new Element()}, playback.viewHooks())));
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
  assert.deepEqual(messages, []); assert.equal(view.fromServer, false);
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
  playback.stopAt(1 / FPS); mock.timers.tick(100);
  assert.deepEqual(video.seeks, [seekOf(1)]);
  video.present(1); requests.at(-1).answer(); await settle();
  assert.deepEqual([view.root.dataset.frame, view.root.dataset.picture, view.still.hidden], [1, 'video', true]);
  // An answer for a frame that was only passed by does not count for the one wanted now.
  playback.stopAt(2 / FPS); playback.stopAt(3 / FPS); requests.at(-1).answer(); await settle();
  assert.deepEqual([view.root.dataset.frame, requests.at(-1).url], [2, 'api/frame/0/3']);
  mock.timers.tick(100); assert.equal(video.seeks.at(-1), seekOf(3));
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

test('a last picture that arrives late does not undo a step made meanwhile', async () => {
  const {playback, times, videos: [video]} = setup();
  video.present(0); await playback.play(); await settle();
  video.position = 2; video.report(60); playback.pause();
  playback.stopAt(playback.time + 1 / FPS); video.report(62);
  assert.deepEqual(times.at(-1), [61 / FPS, false]);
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
  video.present(60); video.position = 2.95; frames.at(-1)();
  assert.equal(playback.playing, true);
  video.position = 2.99; frames.at(-1)();
  assert.equal(playback.playing, false);
  assert.equal(times.at(-1)[0], 3 - 1 / FPS, 'the end time itself belongs to the next picture');
  video.present(89);
  playback.playRange(2, 3, true); await settle(); video.present(60);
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
  const {playback, messages, videos} = setup(2);
  videos.forEach(video => video.present(0));
  let reject; videos[1].starting = new Promise((_, no) => { reject = no; });
  await playback.play(); playback.pause(); videos[1].starting = Promise.resolve();
  await playback.play();
  reject(new Error('interrupted by seek')); await settle();
  assert.equal(playback.playing, true); assert.deepEqual(messages, []);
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

test('a camera that is left stops asking the server', async () => {
  const {playback, requests, messages, views, videos} = await started(2);
  views[1].fromServer = true;
  playback.stopAt(5);
  const left = requests.at(-1); assert.equal(left.url, 'api/frame/1/150');
  videos[0].present(150); assert.equal(left.signal.aborted, false); playback.setCompare(false);
  assert.equal(left.signal.aborted, true);
  await settle();
  assert.deepEqual(messages, []); assert.equal(views[1].still.hidden, true);
});

test('following cameras close small gaps smoothly and jump over large ones', async () => {
  const {playback, views, videos} = setup(2, [0, 1]);
  videos[0].present(0); videos[1].present(30);
  await playback.play(); await settle();
  const follow = position => { videos[1].position = position; videos[1].seeking = false; playback.follow(views[1]); };
  videos[0].position = playback.time = 10; videos[1].seeks.length = 0;
  follow(10.95);
  assert.ok(Math.abs(videos[1].playbackRate - 1.05) < 1e-9, 'behind: slightly faster');
  follow(11.3); assert.equal(videos[1].playbackRate, 0.88);
  follow(11.004); assert.equal(videos[1].playbackRate, 1);
  assert.deepEqual(videos[1].seeks, []);
  follow(12); assert.deepEqual(videos[1].seeks, [11]);
  playback.time = 29.5; playback.follow(views[1]);
  assert.ok(videos[1].paused && views[1].root.classList.contains('outside'), 'its recording has ended');
});
