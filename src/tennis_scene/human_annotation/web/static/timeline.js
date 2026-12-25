// The match on one line and a magnified part of it: sound, clips, marks and the playhead.
import {clamp, clock, fitWindow, segmentPercent, shortName, tickStep, zoomWindow} from './core.js';
import {h} from './ui.js';

const LOUD_DB = 24; // rise drawn at full height; about one moment in a thousand is louder
const RULER = 18, LANE = 26, NARROWEST = 24; // pixels; the first two as in the style sheet
const EDGE = {start: 'start_sec', end: 'end_sec'};

export class Timeline {
  // actions: scrub(phase, time), select(name), resize(phase, name, edge, time), mark(phase, edge, time),
  //          shiftCamera(phase, camera, seconds), viewed()
  constructor(root, actions) {
    this.root = root; this.actions = actions;
    this.overview = root.querySelector('#overview'); this.track = root.querySelector('#track');
    this.canvas = root.querySelector('#wave'); this.bars = root.querySelector('#clip-track');
    this.playhead = root.querySelector('#playhead'); this.hover = root.querySelector('#hover-time');
    this.pending = h('span', {className: 'mark-range', hidden: true});
    this.view = null; this.time = 0; this.rows = []; this.clips = []; this.marks = {in: null, out: null};
    this.problems = new Map(); this.selected = null; this.dragging = false;
    this.following = true; // whether the view turns the page with the playhead
    this.listen();
    new ResizeObserver(() => this.redraw()).observe(this.track);
  }

  // rows: [{name, camera, peaks(view, count) -> Float32Array | null, movable}]
  update({project, rows, selected, marks, problems, editable, lane}) {
    this.extent = project.extent; this.common = project.common; this.clips = project.clips;
    Object.assign(this, {rows, selected, marks, problems, editable});
    this.top = RULER + (lane ? LANE : 0); this.bars.hidden = !lane; // the clips have a lane of their own
    this.view = this.view ? fitWindow(this.view[0], this.view[1] - this.view[0], this.extent) : [...this.extent];
    this.redraw();
  }
  setView(start, span) {
    this.view = fitWindow(start, span, this.extent);
    this.following = this.time >= this.view[0] && this.time <= this.view[1];
    this.redraw(); this.actions.viewed();
  }
  zoom(factor, anchor = this.time) {
    const inside = anchor >= this.view[0] && anchor <= this.view[1];
    const [lo, hi] = zoomWindow(this.view, factor, inside ? anchor : (this.view[0] + this.view[1]) / 2, this.extent);
    this.setView(lo, hi - lo);
  }
  fit() { this.setView(this.extent[0], this.extent[1] - this.extent[0]); }
  // Bring a range into view. The magnification changes only when the range would be too small to
  // adjust or would not fit.
  reveal(start, end) {
    const [lo, hi] = this.view, span = hi - lo, length = end - start, pixels = this.track.clientWidth * length / span;
    const fits = pixels >= NARROWEST && length <= span * 0.9;
    if (fits && start >= lo && end <= hi) return;
    const wanted = fits ? span : Math.max(length * 2.5, 40);
    this.setView((start + end) / 2 - wanted / 2, wanted);
  }
  setTime(time, playing) {
    const jumped = !playing || Math.abs(time - this.time) > 1;
    this.time = time;
    if (!this.view) return;
    const [lo, hi] = this.view, span = hi - lo;
    // Looking elsewhere while playing is allowed until the next jump.
    if (jumped || (time >= lo && time <= hi)) this.following = true;
    if (!this.dragging && this.following && span < this.extent[1] - this.extent[0]
        && (time < lo || time > hi || (playing && time > hi - span * 0.04 && hi < this.extent[1]))) {
      this.setView(playing ? time - span * 0.06 : time - span / 2, span); return;
    }
    this.placeHead();
  }
  placeHead() {
    const [lo, hi] = this.view, inside = this.time >= lo && this.time <= hi;
    this.playhead.hidden = !inside;
    this.playhead.style.left = `${100 * (this.time - lo) / (hi - lo)}%`;
    this.drawPending(); this.drawOverview();
  }
  // From the start mark to the playhead while the end is still open.
  drawPending() {
    const {in: start, out: end} = this.marks, open = start !== null && end === null && this.time > start;
    const segment = open ? segmentPercent(start, this.time, this.view) : null;
    this.pending.hidden = !segment;
    if (segment) { this.pending.style.left = `${segment.left}%`; this.pending.style.width = `${segment.width}%`; }
  }
  redraw() {
    if (!this.view || this.frame) return;
    this.frame = requestAnimationFrame(() => { this.frame = null; this.drawTrack(); this.drawBars(); this.placeHead(); });
  }

  // ---- drawing
  surface(canvas) {
    const scale = window.devicePixelRatio || 1, {width, height} = canvas.getBoundingClientRect();
    const [w, tall] = [Math.max(1, Math.round(width * scale)), Math.max(1, Math.round(height * scale))];
    if (canvas.width !== w || canvas.height !== tall) { canvas.width = w; canvas.height = tall; }
    const context = canvas.getContext('2d');
    context.setTransform(scale, 0, 0, scale, 0, 0); context.clearRect(0, 0, width, height);
    return {context, width, height};
  }
  drawTrack() {
    const {context, width, height} = this.surface(this.canvas), [lo, hi] = this.view, x = time => width * (time - lo) / (hi - lo);
    const ruler = RULER, {top} = this, room = (height - top) / Math.max(1, this.rows.length);
    context.fillStyle = '#0b1113'; context.fillRect(0, ruler, width, height - ruler);
    // Outside this interval at least one camera has no picture, so nothing can be exported.
    context.fillStyle = '#3a2c1c';
    if (this.common[1] <= this.common[0]) context.fillRect(0, ruler, width, height - ruler);
    else {
      if (x(this.common[0]) > 0) context.fillRect(0, ruler, Math.min(width, x(this.common[0])), height - ruler);
      if (x(this.common[1]) < width) context.fillRect(Math.max(0, x(this.common[1])), ruler, width, height - ruler);
    }
    context.font = '12px system-ui, sans-serif'; context.textBaseline = 'middle';
    const step = tickStep(hi - lo, width);
    for (let index = Math.ceil(lo / step); index * step <= hi; index++) {
      const left = x(index * step);
      context.fillStyle = '#223133'; context.fillRect(left, ruler, 1, height - ruler);
      context.fillStyle = '#9db1b3'; context.fillText(clock(index * step, step < 1 ? 1 : 0), left + 4, ruler / 2);
    }
    const count = Math.max(1, Math.floor(width / 2));
    this.rows.forEach((row, index) => {
      const base = top + room * (index + 1) - 1, peaks = row.peaks(this.view, count);
      if (index) { context.fillStyle = '#223133'; context.fillRect(0, top + room * index, width, 1); }
      peaks?.forEach((rise, column) => {
        if (!(rise > 1)) return;
        const loud = clamp(rise / LOUD_DB, 0, 1);
        context.fillStyle = `rgba(182,238,122,${0.25 + 0.75 * loud})`;
        const tall = Math.max(1, loud * (room - 5));
        context.fillRect(column * 2, base - tall, 1.4, tall);
      });
      if (row.name) {
        context.fillStyle = '#0b1113cc'; context.fillRect(0, base - 17, context.measureText(row.name).width + 12, 17);
        context.fillStyle = '#e8f0f0'; context.fillText(row.name, 6, base - 8);
      }
    });
  }
  drawOverview() {
    const {context, width, height} = this.surface(this.overview), [lo, hi] = this.extent, x = time => width * (time - lo) / (hi - lo);
    context.fillStyle = '#0b1113'; context.fillRect(0, 0, width, height);
    context.fillStyle = '#ffffff26'; context.fillRect(x(this.view[0]), 0, Math.max(3, x(this.view[1]) - x(this.view[0])), height);
    for (const clip of this.clips) {
      const decided = clip.score && clip.score.status !== 'auto';
      context.fillStyle = clip.name === this.selected ? '#ffffff' : this.problems.has(clip.name) ? '#f3c77a' : decided ? '#4d9a9c' : '#8fc266';
      context.fillRect(x(clip.start_sec), 4, Math.max(2, x(clip.end_sec) - x(clip.start_sec)), height - 8);
    }
    context.fillStyle = '#ffffff'; context.fillRect(x(this.time) - 1, 0, 2, height);
  }
  drawBars() {
    const bars = [], place = (element, start, end) => {
      const segment = segmentPercent(start, end, this.view);
      if (!segment) return;
      element.style.left = `${segment.left}%`; element.style.width = `${segment.width}%`; bars.push(element);
    };
    const edges = this.editable ? () => [h('i', {className: 'edge start'}), h('i', {className: 'edge end'})] : () => [];
    const wide = clip => this.track.clientWidth * (clip.end_sec - clip.start_sec) / (this.view[1] - this.view[0]) >= NARROWEST;
    for (const clip of this.clips) {
      const draft = this.draft?.name === clip.name ? this.draft : clip;
      place(h('button', {type: 'button', className: 'clip-bar', title: `${clip.name}  ${clock(clip.start_sec)} – ${clock(clip.end_sec)}`,
        dataset: {clip: clip.name}, ariaLabel: `${clip.name} を選ぶ`, ariaPressed: clip.name === this.selected,
        classes: {active: clip.name === this.selected, problem: this.problems.has(clip.name), scored: clip.score && clip.score.status !== 'auto'}},
      wide(draft) ? h('span', {}, shortName(clip.name)) : null, ...edges()), draft.start_sec, draft.end_sec);
    }
    const {in: start, out: end} = this.marks;
    if (start !== null && end !== null && end > start) place(h('span', {className: 'mark-range'}), start, end);
    for (const [edge, time, label] of [['in', start, '開始'], ['out', end, '終了']]) {
      if (time !== null) place(h('span', {className: `mark-point mark-${edge}`, dataset: {mark: edge}, title: `${label} ${clock(time)}`}, h('b', {}, label)), time, time);
    }
    this.bars.replaceChildren(this.pending, ...bars);
  }

  // ---- pointer
  at(event, element = this.track, range = this.view) {
    const {left, width} = element.getBoundingClientRect();
    return range[0] + clamp((event.clientX - left) / width, 0, 1) * (range[1] - range[0]);
  }
  // Follow one pointer until it is released; `end(false)` means the drag was interrupted.
  follow(event, move, end) {
    const target = event.currentTarget, id = event.pointerId;
    target.setPointerCapture(id); this.dragging = true;
    const finish = completed => release => {
      if (release.pointerId !== id) return;
      this.dragging = false; listeners.abort(); end(completed, release);
    };
    const listeners = new AbortController(), {signal} = listeners;
    target.addEventListener('pointermove', next => { if (next.pointerId === id) move(next); }, {signal});
    target.addEventListener('pointerup', finish(true), {signal});
    target.addEventListener('pointercancel', finish(false), {signal});
  }
  listen() {
    const scrub = (element, range) => event => {
      if (event.button !== 0) return;
      const time = pointer => this.at(pointer, element, range());
      this.actions.scrub('start', time(event));
      this.follow(event, next => this.actions.scrub('move', time(next)), () => this.actions.scrub('end'));
    };
    this.overview.addEventListener('pointerdown', scrub(this.overview, () => this.extent));
    const scrubTrack = scrub(this.canvas, () => this.view);
    this.canvas.addEventListener('pointerdown', event => {
      const row = event.button === 0 && this.rowAt(event);
      if (row?.movable) this.dragCamera(event, row); else scrubTrack(event);
    });
    this.bars.addEventListener('pointerdown', event => {
      if (event.button !== 0) return;
      const mark = event.target.closest('.mark-point')?.dataset.mark, bar = event.target.closest('.clip-bar');
      const edge = event.target.classList.contains('edge') && (event.target.classList.contains('start') ? 'start' : 'end');
      if (mark && this.editable) this.dragEdge(event, time => this.actions.mark('move', mark, time), () => this.actions.mark('end', mark));
      else if (bar && edge) this.dragClip(event, bar.dataset.clip, edge);
      else if (bar) this.actions.select(bar.dataset.clip);
      else scrub(this.bars, () => this.view)(event);
    });
    this.bars.addEventListener('click', event => { // from the keyboard; the pointer selects on press
      const bar = event.target.closest('.clip-bar');
      if (bar && event.detail === 0) this.actions.select(bar.dataset.clip);
    });
    this.track.addEventListener('wheel', event => {
      event.preventDefault();
      const pixels = event.deltaMode === 1 ? 32 : 1, [lo, hi] = this.view;
      const sideways = event.shiftKey ? event.deltaY || event.deltaX : event.deltaX;
      if (Math.abs(sideways) > Math.abs(event.shiftKey ? 0 : event.deltaY)) {
        this.setView(lo + (hi - lo) * sideways * pixels / this.track.clientWidth, hi - lo);
      } else if (event.deltaY) this.zoom(Math.exp(clamp(event.deltaY * pixels, -300, 300) * 0.002), this.at(event));
    }, {passive: false});
    this.track.addEventListener('pointermove', event => {
      this.hover.hidden = false; this.hover.textContent = clock(this.at(event));
      const {left, width} = this.track.getBoundingClientRect();
      this.hover.style.left = `${clamp(event.clientX - left, 34, width - 34)}px`;
      this.canvas.classList.toggle('movable', event.target === this.canvas && !!this.rowAt(event)?.movable);
    });
    this.track.addEventListener('pointerleave', () => { this.hover.hidden = true; });
  }
  rowAt(event) {
    const {top, height} = this.canvas.getBoundingClientRect(), y = event.clientY - top - this.top;
    return y < 0 ? null : this.rows[Math.floor(y / ((height - this.top) / this.rows.length))] ?? null;
  }
  dragEdge(event, move, end) { this.follow(event, next => move(this.at(next)), end); }
  dragClip(event, name, edge) {
    const clip = this.clips.find(item => item.name === name), field = EDGE[edge], shortest = 0.05;
    const limit = time => edge === 'start' ? Math.min(time, clip.end_sec - shortest) : Math.max(time, clip.start_sec + shortest);
    this.draft = {...clip};
    this.follow(event, next => {
      this.draft[field] = limit(this.at(next)); this.drawBars(); this.actions.resize('move', name, edge, this.draft[field]);
    }, completed => {
      const time = this.draft[field], changed = completed && time !== clip[field];
      this.draft = null; this.redraw(); this.actions.resize(changed ? 'end' : 'cancel', name, edge, time);
    });
  }
  // Moving a camera's sound to the right means its recording has to start later on the shared clock.
  dragCamera(event, row) {
    const from = event.clientX, perPixel = (this.view[1] - this.view[0]) / this.canvas.getBoundingClientRect().width;
    let moved = false;
    this.follow(event, next => {
      moved ||= Math.abs(next.clientX - from) > 3;
      if (moved) this.actions.shiftCamera('move', row.camera, (from - next.clientX) * perPixel);
    }, (completed, release) => {
      if (moved) this.actions.shiftCamera(completed ? 'end' : 'cancel', row.camera, (from - release.clientX) * perPixel);
      else if (completed) { this.actions.scrub('start', this.at(release)); this.actions.scrub('end'); }
    });
  }
}
