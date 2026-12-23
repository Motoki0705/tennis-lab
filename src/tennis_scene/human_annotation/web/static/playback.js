// Pictures and the shared clock. The same <video> plays and shows the paused frame, so
// stopping never blanks the screen. A paused frame counts as exact only after the browser
// has reported the time stamp of the picture on screen; otherwise the server's frame is used.
// Small steps show the server's frame first: it has the neighbours at hand, while the browser
// decodes from the last key frame for every seek.
import {clamp, clock, frameAt, frameOfMediaTime, insideFrame, roundHalfEven, timeOfFrame} from './core.js';

const SLOW_MS = 3000; // a seek that takes longer: show the server's frame meanwhile
const REPORT_MS = 300; // a finished seek has reported its picture by then, or the report is lost
const AIMS = [0.5, 0.25]; // the part of the frame's display time to seek to, one attempt each
const MAX_UNCONFIRMED = 3; // frames in a row without a confirmed picture before using the server only
const NEARBY = 24; // frames; a longer way is no small step, and the server has to seek as well
const REST_MS = 400; // the person has stopped stepping: the <video> follows to the frame on screen
const READY_MS = 150; // a picture stays this long: the server gets ready for small steps from it
const RESYNC_SEC = 0.4; // farther apart than this, a following camera jumps

export class CameraView {
  // parts: {root, video, still (a canvas), caption, notice}; hooks: shown, lateFrame, serverFrames, failed
  constructor(index, source, parts, hooks) {
    Object.assign(this, parts);
    this.index = index; this.source = source; this.hooks = hooks;
    this.attached = false;
    this.wanted = null; // frame the paused picture has to show, null outside the recording
    this.shown = null; // frame the <video> is known to show
    this.pending = null; // frame being sought for the paused picture
    this.rest = null; this.rested = false; // after a small step: the timer, and whether the <video> may follow
    this.asked = null; // frame last asked of the server, which has the neighbours of that one at hand
    this.stillFrame = null; // frame of the server picture on top of the <video>
    this.queued = null; // playback position to seek once the current seek is done
    this.ticket = 0; // outdates the callbacks of earlier seeks
    this.unconfirmed = 0; this.request = null; this.unplayable = false;
    this.fromServer = typeof this.video.requestVideoFrameCallback !== 'function';
    this.video.addEventListener('seeked', () => {
      if (this.queued !== null) this.jump(this.queued);
      else if (this.pending !== null) this.limit(REPORT_MS);
      else if (this.wanted === null) this.clearStill(); // playing on from here
      else this.advance();
    });
    this.video.addEventListener('error', () => {
      if (!this.attached) return;
      this.unplayable = this.fromServer = true; this.abandon(); this.hooks.failed(this); this.advance();
    });
  }
  get ready() { return this.shown !== null || this.stillFrame !== null || this.root.classList.contains('outside'); }
  get position() { return this.queued ?? this.video.currentTime; }
  get nearby() { const from = this.stillFrame ?? this.shown; return from !== null && Math.abs(this.wanted - from) <= NEARBY; }

  attach() {
    if (this.attached) return;
    this.attached = true; this.unplayable = false; this.unconfirmed = 0;
    this.fromServer = typeof this.video.requestVideoFrameCallback !== 'function';
    this.video.preload = 'auto'; this.video.src = `api/media/${this.index}`;
  }
  // Dropping the source also ends the HTTP stream and frees the decoder and its buffers.
  release() {
    if (!this.attached) return;
    this.attached = false; this.abandon(); this.clearStill();
    this.wanted = this.shown = this.queued = null;
    this.video.pause(); this.video.removeAttribute('src'); this.video.load();
    this.outside(false); this.caption.textContent = '';
  }
  setRate(rate) {
    if (Math.abs(this.video.playbackRate - rate) > 0.004) this.video.playbackRate = rate;
  }
  outside(yes) {
    this.root.classList.toggle('outside', yes);
    this.notice.textContent = yes ? 'この時刻の映像はありません' : '';
  }

  // ---- paused picture
  show(frame) {
    if (frame !== this.wanted) this.rested = false;
    this.wanted = frame; this.outside(frame === null);
    if (frame === null) { this.abandon(); this.clearStill(); this.caption.textContent = ''; this.hooks.shown(this); return; }
    this.advance();
  }
  advance() {
    if (!this.attached || this.wanted === null) return;
    if (this.fromServer) { void this.fetchStill(true); return; }
    if (this.shown === this.wanted) { this.confirmed(); return; }
    if (this.nearby && !this.rested) { this.step(); return; }
    if (this.pending !== null) return; // one seek at a time; the newest frame follows it
    this.endStep(); this.shown = null;
    // A picture is reported before its seek is over. Reports get lost when seeks overlap, so
    // the next one starts at `seeked`.
    if (this.video.seeking) { this.limit(SLOW_MS); return; }
    this.pending = this.wanted; this.aim(0);
  }
  step() {
    this.endStep();
    this.rest = setTimeout(() => { this.rest = null; this.rested = true; this.advance(); }, REST_MS);
    void this.fetchStill(false);
  }
  aim(attempt) {
    this.attempt = attempt; ++this.ticket;
    this.video.currentTime = insideFrame(this.pending, this.source.fps, AIMS[attempt]);
    this.expectPicture(this.ticket); this.limit(SLOW_MS);
  }
  limit(milliseconds) {
    const {ticket} = this;
    clearTimeout(this.timer); this.timer = setTimeout(() => this.notConfirmed(ticket), milliseconds);
  }
  expectPicture(ticket) {
    this.video.requestVideoFrameCallback((now, {mediaTime}) => {
      if (ticket !== this.ticket) return;
      const frame = frameOfMediaTime(mediaTime, this.source.fps);
      if (frame !== this.pending) { this.expectPicture(ticket); return; } // from before this seek
      clearTimeout(this.timer); this.pending = null; this.shown = frame; this.unconfirmed = 0;
      this.advance();
    });
  }
  confirmed() {
    this.endStep(); this.clearStill(); this.describe(this.shown); this.hooks.shown(this);
    if (this.asked === null || Math.abs(this.asked - this.shown) > NEARBY) this.idle = setTimeout(() => this.prepare(), READY_MS);
  }
  // Otherwise the first small step would wait until the server has found the place.
  async prepare() {
    this.asked = this.shown;
    try { await (await fetch(`api/frame/${this.index}/${this.shown}`)).blob(); } catch { this.asked = null; } // the step itself will tell
  }
  notConfirmed(ticket) {
    if (ticket !== this.ticket) return;
    if (document.hidden) { this.abandon(); return; } // nothing is drawn; asked again when visible
    if (this.video.seeking || this.video.readyState < 2) { // merely slow: keep waiting for the video
      void this.fetchStill(true); this.limit(SLOW_MS); return;
    }
    const current = this.pending !== null && this.pending === this.wanted;
    if (current && this.attempt + 1 < AIMS.length) { this.aim(this.attempt + 1); return; }
    this.abandon();
    if (!current) { this.advance(); return; }
    if (++this.unconfirmed >= MAX_UNCONFIRMED) { this.fromServer = true; this.hooks.serverFrames(this); }
    void this.fetchStill(true);
  }
  abandon() { ++this.ticket; this.pending = null; clearTimeout(this.timer); this.endStep(); }
  endStep() { clearTimeout(this.rest); clearTimeout(this.idle); this.rest = null; }
  // `substitute`: the browser could not show the frame by itself, and the caption says so.
  async fetchStill(substitute) {
    if (this.request) return; // one at a time; the newest follows
    if (this.stillFrame === this.wanted) { this.describe(this.wanted, substitute); return; }
    const request = this.request = new AbortController(), frame = this.asked = this.wanted;
    try {
      const response = await fetch(`api/frame/${this.index}/${frame}`, {signal: request.signal});
      if (!response.ok) throw new Error((await response.json()).detail);
      const image = await createImageBitmap(await response.blob());
      if (this.request !== request) { image.close(); return; }
      // The picture changes together with its number; an <img> would still be loading.
      this.still.width = image.width; this.still.height = image.height;
      this.still.getContext('bitmaprenderer').transferFromImageBitmap(image);
      this.still.hidden = false; this.stillFrame = frame;
      this.describe(frame, substitute); this.hooks.shown(this);
    } catch (error) {
      if (!request.signal.aborted) this.hooks.failed(this, error);
      return;
    } finally { if (this.request === request) this.request = null; }
    if (this.wanted !== null && this.wanted !== frame && this.shown !== this.wanted) void this.fetchStill(substitute);
  }
  clearStill() {
    this.request?.abort(); this.request = null; this.stillFrame = null; this.still.hidden = true;
  }
  describe(frame, substitute = false) {
    this.root.dataset.frame = frame; this.root.dataset.picture = this.stillFrame === null ? 'video' : 'server';
    this.caption.textContent = `元動画 ${clock(frame / this.source.fps)} · コマ ${frame}${substitute ? '（サーバーの画像）' : ''}`;
  }

  // ---- playback
  start(local, rate) {
    this.abandon(); this.request?.abort(); this.request = null; this.outside(false); this.wanted = null;
    delete this.root.dataset.frame; this.caption.textContent = '';
    this.setRate(rate);
    // The <video> usually has the paused picture already, so playing on from it needs no seek. Right
    // after a small step the server's picture stays on top until the <video> has got there.
    const {fps} = this.source, there = this.shown ?? Math.floor(this.position * fps + 0.01);
    if (there !== roundHalfEven(local * fps)) this.jump(local);
    if (!this.video.seeking) this.clearStill();
    this.watch();
    return this.video.play();
  }
  jump(local) {
    this.shown = null;
    if (this.video.seeking) { this.queued = local; return; }
    this.queued = null; this.video.currentTime = local;
  }
  stop() { this.queued = null; this.video.pause(); }
  // Remember which frame is on screen, including the last one that arrives after pausing.
  watch() {
    if (typeof this.video.requestVideoFrameCallback !== 'function') return;
    const ticket = ++this.ticket;
    const next = (now, {mediaTime}) => {
      if (ticket !== this.ticket) return;
      this.shown = frameOfMediaTime(mediaTime, this.source.fps);
      if (this.video.paused) { this.hooks.lateFrame(this); return; }
      this.hooks.shown(this);
      this.video.requestVideoFrameCallback(next);
    };
    this.video.requestVideoFrameCallback(next);
  }
}

export class Playback {
  // hooks: time(time, playing), failed(message), broken(message) when pictures cannot be loaded, layout()
  constructor(hooks) {
    this.hooks = hooks; this.views = [];
    this.selected = 0; this.compare = false; this.playing = false;
    this.time = 0; this.extent = [0, 0]; this.rate = 1; this.range = null;
    this.muted = false; this.volume = 0.7; this.epoch = 0;
  }
  viewHooks() {
    return {
      shown: view => { if (view === this.master) this.dropPrevious(); },
      lateFrame: view => {
        if (this.playing) return;
        // The picture of the selected camera defines the time, unless the person has already moved on.
        if (view !== this.master || view.rest !== null) { view.advance(); return; }
        this.time = timeOfFrame(view.source, view.shown); this.showPaused(); this.emit();
      },
      serverFrames: view => this.hooks.failed(
        `${view.source.camera_id} は停止位置がブラウザで合わないため、停止中はサーバーの画像を表示します。`),
      failed: (view, error) => {
        if (error) { this.hooks.broken(`${view.source.camera_id} の停止画像を読めません（${error.message}）`); return; }
        if (view === this.master && this.playing) this.pause();
        this.hooks.broken(`${view.source.camera_id} の動画をこのブラウザで再生できません。停止画像は確認できます。`);
      },
    };
  }
  setViews(views) {
    this.views = views;
    views.forEach(view => view.video.addEventListener('ended', () => {
      if (!this.playing || view !== this.master) return;
      const {range} = this, last = timeOfFrame(view.source, view.source.frame_count - 1);
      if (range?.repeat) { this.stopAt(range.start); void this.play(); } else { this.range = null; this.stopAt(last); }
    }));
  }
  get master() { return this.views[this.selected]; }
  visible(view) { return this.compare || view === this.master; }

  // Offsets may change while playing; the following cameras then catch up by themselves.
  load(project) {
    this.extent = project.extent;
    this.views.forEach((view, index) => { view.source = project.sources[index]; });
    if (this.playing) return;
    this.time = clamp(this.time, ...this.extent); this.showPaused(); this.emit();
  }
  emit() { this.hooks.time(this.time, this.playing); }

  // ---- which cameras are on screen. Only those are streamed.
  layout() {
    for (const view of this.views) {
      const visible = this.visible(view);
      view.root.classList.toggle('selected', view === this.master);
      view.root.classList.remove('previous');
      if (visible) { view.root.hidden = false; view.attach(); }
    }
    // The camera being left stays on screen until the new one has a picture.
    for (const view of this.views) {
      if (this.visible(view) || !view.attached) continue;
      if (this.master.ready) this.remove(view); else view.root.classList.add('previous');
    }
    this.applySound(); this.hooks.layout();
  }
  remove(view) { view.root.classList.remove('previous'); view.root.hidden = true; view.release(); }
  dropPrevious() {
    for (const view of this.views) if (view.root.classList.contains('previous')) this.remove(view);
  }
  rearrange(change) {
    const {playing} = this;
    if (playing) { ++this.epoch; cancelAnimationFrame(this.raf); this.playing = false; this.views.forEach(view => view.stop()); }
    change(); this.layout();
    if (playing && frameAt(this.master.source, this.time) !== null) void this.play();
    else { this.showPaused(); this.emit(); }
  }
  select(index) { if (index !== this.selected) this.rearrange(() => { this.selected = index; }); }
  setCompare(compare) { if (compare !== this.compare) this.rearrange(() => { this.compare = compare; }); }
  setSound(muted, volume) { this.muted = muted; this.volume = volume; this.applySound(); }
  applySound() {
    for (const view of this.views) { view.video.muted = this.muted || view !== this.master; view.video.volume = this.volume; }
  }

  // ---- shared clock
  showPaused() { for (const view of this.views) if (this.visible(view)) view.show(frameAt(view.source, this.time)); }
  // Move without changing whether the match plays.
  seek(time) {
    if (!this.playing || frameAt(this.master.source, clamp(time, ...this.extent)) === null) { this.stopAt(time); return; }
    this.moveTo(time);
    for (const view of this.views) {
      if (this.visible(view) && frameAt(view.source, this.time) !== null) view.jump(this.time + view.source.offset_sec);
    }
    this.emit();
  }
  moveTo(time) {
    this.time = clamp(time, ...this.extent);
    if (this.range && (this.time < this.range.start || this.time >= this.range.end)) this.range = null;
  }
  async play() {
    if (this.playing) return;
    const {master} = this, {source} = master;
    if (frameAt(source, this.time) === null) { this.hooks.failed(`${source.camera_id} にはこの時刻の映像がありません。`); return; }
    const epoch = ++this.epoch;
    this.playing = true; this.applySound(); this.emit();
    try {
      const started = master.start(this.time + source.offset_sec, this.rate);
      for (const view of this.views) if (view !== master && this.visible(view)) this.follow(view);
      await started;
    } catch (error) {
      if (epoch !== this.epoch) return; // an interrupted start of an earlier playback
      this.stopAt(this.time); this.hooks.failed(`再生できません（${error.message}）`); return;
    }
    if (epoch === this.epoch) this.tick();
  }
  // Play one interval and stop on its last picture, or start it again.
  playRange(start, end, repeat = false) {
    this.range = {start, end, repeat};
    if (this.playing) this.seek(start); else { this.time = clamp(start, ...this.extent); void this.play(); }
  }
  pause() {
    if (!this.playing) return;
    const {source, shown, position} = this.master;
    // The picture on screen defines the time, so nothing moves when playback stops.
    const known = shown !== null && Math.abs(shown / source.fps - position) < 0.25;
    this.stopAt((known ? shown / source.fps : position) - source.offset_sec);
  }
  stopAt(time) {
    if (this.playing) { ++this.epoch; this.playing = false; cancelAnimationFrame(this.raf); this.views.forEach(view => view.stop()); }
    this.moveTo(time); this.showPaused(); this.emit();
  }
  toggle() { if (this.playing) this.pause(); else void this.play(); }
  setRate(rate) {
    if (rate === this.rate) return;
    this.rate = rate; for (const view of this.views) view.setRate(rate);
  }
  tick() {
    if (!this.playing) return;
    const {source} = this.master;
    this.time = this.master.position - source.offset_sec;
    if (this.range && this.time >= this.range.end - 0.5 / source.fps) {
      const {start, end, repeat} = this.range;
      if (!repeat) { this.range = null; this.stopAt(end - 1 / source.fps); return; }
      this.seek(start);
    }
    for (const view of this.views) if (view !== this.master && this.visible(view)) this.follow(view);
    this.emit();
    this.raf = requestAnimationFrame(() => this.tick());
  }
  // Small differences are closed by playing slightly faster or slower, without visible jumps.
  follow(view) {
    if (frameAt(view.source, this.time) === null) { view.stop(); view.outside(true); return; }
    const local = this.time + view.source.offset_sec;
    if (view.video.paused) {
      const {epoch} = this;
      view.start(local, this.rate).catch(error => {
        if (epoch !== this.epoch) return;
        this.pause(); this.hooks.failed(`${view.source.camera_id} を再生できません（${error.message}）`);
      });
      return;
    }
    const behind = local - view.position;
    if (Math.abs(behind) <= RESYNC_SEC) view.setRate(this.rate * (Math.abs(behind) < 0.012 ? 1 : clamp(1 + behind, 0.88, 1.12)));
    else if (!view.video.seeking) view.jump(local);
  }
}
