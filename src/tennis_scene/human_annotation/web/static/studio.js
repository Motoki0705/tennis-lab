// Start-up, shared state, saving and the keyboard. The panels receive this object as `app`.
import {Api} from './api.js';
import {ClipPanel} from './clips.js';
import {changeBetween, clamp, clipProblems, clock, frameAt, panPicture, parseClock, timeOfFrame, zoomPicture} from './core.js';
import {ExportPanel, Jobs} from './exporting.js';
import {CameraView, Playback} from './playback.js';
import {ScorePanel} from './scoring.js';
import {Sound} from './sound.js';
import {SyncPanel} from './sync.js';
import {Timeline} from './timeline.js';
import {$, ask, h, notice, on} from './ui.js';

const STEPS = ['sync', 'segment', 'score', 'export'];
const RATES = [0.25, 0.5, 1, 1.5, 2, 4], FASTEST = 16;
const PREFERENCES = {autoAdd: true, autoNext: true, compare: false, lead: 0, gapRate: 1, arrow: 1, rate: 1, muted: false, volume: 0.7};
const SPANS = {sync: Infinity, segment: 90, score: 40, export: Infinity}; // seconds first shown per step
const SOUND_POLL_MS = 1500, RETRY_MS = 2000;

function recall(key) {
  try { return JSON.parse(localStorage.getItem(key)) ?? {}; } catch { return {}; } // only the look of the page
}
const report = error => notice(error.message, {error: true});

class Studio {
  constructor(project) {
    this.project = project; this.prefs = {...PREFERENCES, ...recall('annotation:preferences')};
    this.step = null; this.selected = null; this.repeating = false; this.pending = 0;
    this.marks = {in: null, out: null}; this.problems = new Map(); this.queue = Promise.resolve();
    this.api = new Api(() => this.lost()); this.api.session = project.session;
    this.sound = new Sound(project.sources.length); this.hearing = !project.read_only; // whether more sound may arrive
    this.playback = new Playback({time: (time, playing) => this.moved(time, playing),
      failed: message => notice(message, {error: true, key: 'video'}), broken: message => this.pictureLost(message), layout: () => this.drawCameras()});
    this.timeline = new Timeline($('transport'), {
      scrub: (phase, time) => this.scrub(phase, time), select: name => this.select(name, {reveal: false}),
      resize: (...details) => this.clips.drag(...details), mark: (...details) => this.dragMark(...details),
      shiftCamera: (...details) => this.sync.drag(...details), viewed: () => this.remember(),
    });
    this.jobs = new Jobs(this); this.sync = new SyncPanel(this); this.clips = new ClipPanel(this);
    this.scoring = new ScorePanel(this); this.exporting = new ExportPanel(this);
    this.buildViews(); this.sync.build(project); this.listen();
    this.restore();
  }
  get clip() { return this.project.clips.find(clip => clip.name === this.selected) ?? null; }
  get saving() { return this.pending > 0; }

  // ---- where the person left off
  get placeKey() { return `annotation:place:${this.project.match_path}`; }
  restore() {
    const {project} = this, place = recall(this.placeKey), [start, end] = project.extent, inside = time => time >= start && time <= end;
    this.reference = place.reference < project.sources.length ? place.reference : 0;
    this.spans = {...SPANS, ...place.spans};
    if (place.marks && Object.values(place.marks).every(time => time === null || inside(time))) this.marks = place.marks;
    this.playback.selected = place.camera < project.sources.length ? place.camera : 0;
    this.playback.time = inside(place.time) ? place.time : clamp(project.common[0], start, end);
    this.playback.setSound(this.prefs.muted, this.prefs.volume);
    this.selected = project.clips.some(clip => clip.name === place.clip) ? place.clip : null;
    this.scoring.load(project); this.problems = clipProblems(project);
    const step = STEPS.includes(place.step) ? place.step : project.clips.length ? 'segment' : 'sync';
    this.playback.compare = step === 'sync' || this.prefs.compare;
    this.playback.layout(); this.playback.load(project);
    this.enterStep(step); this.exporting.recheck(0);
  }
  remember() {
    this.placeTimer ??= setTimeout(() => this.storePlace(), 800);
  }
  storePlace() {
    clearTimeout(this.placeTimer); this.placeTimer = null;
    const {step, marks, reference, selected, spans, timeline: {view}} = this;
    if (view) spans[step] = view[1] - view[0] >= this.project.extent[1] - this.project.extent[0] ? null : view[1] - view[0];
    localStorage.setItem(this.placeKey, JSON.stringify({step, marks, reference, clip: selected, spans,
      camera: this.playback.selected, time: this.playback.time}));
  }
  setPreference(name, value) {
    this.prefs[name] = value; localStorage.setItem('annotation:preferences', JSON.stringify(this.prefs));
    this.refresh();
  }

  // ---- saving. Changes are made one at a time, each on the result of the one before.
  // Resolves to false when the person decided against the change.
  edit(build, options = {}) {
    if (!options.offsets) this.sync.flush().catch(report); // queued ahead of this change
    ++this.pending; this.drawSaved();
    const run = this.queue.then(() => this.save(build, options)).finally(() => { --this.pending; this.drawSaved(); this.refresh(); });
    this.queue = run.catch(() => {});
    return run;
  }
  async save(build, {accepted = () => {}, failedAt = null}) {
    if (this.project.read_only) throw new Error('見るだけの画面なので、変更できません。');
    const operation = {revision: this.project.revision, ...build(this.project)}, {action} = operation;
    try {
      if (!['undo', 'redo', 'offsets'].includes(action) && this.project.clips.some(clip => clip.score)
          && !await this.agree(await this.api.json('edit/preview', operation))) return false;
      accepted();
      this.apply(await this.api.json('edit', operation));
      return true;
    } catch (error) {
      if (error.status === 409) await this.reload();
      if (failedAt) this.select(failedAt);
      throw error.status === 409 ? new Error('ほかの画面で変更されていたため、最新の内容を読み直しました。もう一度操作してください。') : error;
    }
  }
  async agree({changed_clips: changed, broken_chain_clips: broken}) {
    const lines = [];
    if (changed.length) lines.push(`入力済みの ${changed.length}件のカウントが計算し直されます: ${changed.join('、')}`);
    if (broken.length) lines.push(`${broken.length}件で前のクリップとのつながりが切れます。直し方は「3 カウント」に表示します: ${broken.join('、')}`);
    if (!lines.length) return true;
    $('saved').textContent = '確認待ち';
    try { return await ask({title: 'ほかのクリップのカウントにも影響します', lines, accept: '変更する'}); } finally { this.drawSaved(); }
  }
  async revert(action = 'undo') {
    let before;
    await this.edit(project => { before = project; return {action}; });
    const {text, clip} = changeBetween(before, this.project);
    if (clip) this.select(clip, {seek: this.step !== 'sync'});
    notice(`${action === 'undo' ? '取り消しました' : 'やり直しました'}: ${text}`, {key: 'undo'});
  }
  undo() { return this.revert(); }
  apply(project) {
    this.project = project;
    if (!this.clip) this.selected = null;
    this.problems = clipProblems(project); this.scoring.load(project);
    this.playback.load(this.sync.shown); this.exporting.recheck(); this.refresh();
  }
  async reload() {
    const {session} = this.api, project = await this.api.project();
    if (project.session !== session) location.reload(); else this.apply(project);
  }
  // The videos break off together with the server, so the page then starts afresh where it was.
  lost() {
    if (this.reconnecting) return;
    this.reconnecting = true; $('banner').hidden = false;
    const retry = () => this.api.project().then(() => location.reload(), () => setTimeout(retry, RETRY_MS));
    setTimeout(retry, RETRY_MS);
  }
  // Only a server that still answers leaves the picture itself as the cause.
  async pictureLost(message) {
    try { await this.api.request('jobs'); } catch (error) { if (error.status === 409) location.reload(); return; }
    notice(message, {error: true, key: 'video'});
  }

  // ---- what is on screen
  enterStep(step) {
    if (this.step) { this.storePlace(); this.sync.flush().catch(report); }
    this.step = step; document.body.dataset.step = step;
    this.repeating = false;
    this.playback.setCompare(step === 'sync' || this.prefs.compare);
    this.refresh();
    const span = this.spans[step] ?? Infinity, {time} = this.playback;
    this.timeline.setView(Number.isFinite(span) ? time - span * 0.3 : this.project.extent[0], Number.isFinite(span) ? span : Number.MAX_VALUE);
    if (step === 'score' && this.project.match && !this.clip) {
      const first = this.scoring.firstUndecided();
      if (first) this.select(first.name);
    }
    if (step === 'export') this.exporting.recheck(0);
    this.remember();
  }
  // `reveal` brings the clip into the timeline's view; a clip chosen there is in view already.
  select(name, {seek = true, play = false, reveal = true} = {}) {
    this.repeating = false; this.selected = name;
    const {clip} = this;
    if (clip) {
      if (play) this.playClip(clip); else if (seek) this.playback.stopAt(clip.start_sec);
      if (reveal) this.timeline.reveal(clip.start_sec, clip.end_sec);
    }
    this.remember(); this.refresh();
  }
  playClip(clip) { this.playback.playRange(clip.start_sec, clip.end_sec, this.repeating); }
  setMarks(marks) { this.marks = marks; this.remember(); this.refresh(); }
  setReference(camera) { this.reference = camera; this.remember(); this.refresh(); }
  offsetsMoved() { this.playback.load(this.sync.shown); this.refresh(); }
  rowDetail(clip) {
    if (this.step === 'score') return this.scoring.rowDetail(clip);
    if (this.step === 'export') return this.exporting.rowDetail(clip);
    return h('span', {className: 'detail'}, this.problems.has(clip.name) ? h('em', {}, '要確認') : '');
  }
  jobChanged(job, finished) {
    if (job.kind === 'sync' || !job.kind) this.sync.jobChanged(job, finished);
    else { this.sync.jobChanged({}, false); if (finished) this.exporting.finished(job); }
    this.refresh();
  }
  refresh() {
    const {project, step, marks, selected, problems} = this, {clips} = project, editable = !project.read_only;
    const shown = this.sync.shown, comparing = step === 'sync';
    const rows = comparing
      ? shown.sources.map((source, camera) => ({name: source.camera_id, camera, movable: editable && camera !== this.reference,
        peaks: (view, count) => this.sound.camera(camera, source, view, count)}))
      : [{name: '', camera: null, movable: false, peaks: (view, count) => this.sound.mixed(shown, view, count)}];
    this.timeline.update({project: shown, rows, selected, marks, problems, editable: editable && step === 'segment', lane: !comparing});
    const decided = clips.filter(clip => clip.score && clip.score.status !== 'auto').length;
    const exported = [...this.exporting.states.values()].filter(({state}) => state === 'exported').length;
    const progress = {sync: '', segment: clips.length ? `${clips.length}件` : '', score: clips.length ? `${decided}/${clips.length}` : '', export: clips.length ? `${exported}/${clips.length}` : ''};
    for (const tab of $('steps').children) {
      tab.setAttribute('aria-current', tab.dataset.step === step ? 'step' : 'false');
      tab.querySelector('small').textContent = progress[tab.dataset.step];
    }
    this.sync.render(); this.clips.render(); this.scoring.render(); this.exporting.render(); this.drawControls();
  }
  drawSaved() {
    $('saved').textContent = this.project.read_only ? '見るだけの画面' : this.saving ? '保存中…' : '保存済み';
    $('undo').disabled = !this.saving && !this.project.can_undo; $('redo').disabled = this.saving || !this.project.can_redo;
  }
  drawControls() {
    this.drawSaved();
    for (const button of $('rates').children) button.setAttribute('aria-pressed', Number(button.dataset.rate) === this.prefs.rate);
    $('arrow').value = this.prefs.arrow; $('volume').value = this.prefs.volume;
    $('mute').textContent = this.prefs.muted ? '🔇' : '🔊'; $('mute').setAttribute('aria-pressed', this.prefs.muted);
    this.setRate();
  }
  drawCameras() {
    const {playback} = this;
    $('viewers').classList.toggle('compare', playback.compare);
    for (const button of $('cameras').querySelectorAll('[data-camera]')) button.setAttribute('aria-pressed', Number(button.dataset.camera) === playback.selected);
    $('compare').setAttribute('aria-pressed', playback.compare);
  }
  // Between rallies, playback may be faster than inside one.
  setRate() {
    const waiting = this.step === 'segment' && this.marks.in === null && !this.playback.range;
    this.playback.setRate(Math.min(FASTEST, this.prefs.rate * (waiting ? this.prefs.gapRate : 1)));
  }
  moved(time, playing) {
    if (document.activeElement !== $('time')) $('time').value = clock(time);
    if (this.wasPlaying !== playing) { this.wasPlaying = playing; $('play').textContent = playing ? '❚❚ 停止' : '▶ 再生'; document.body.classList.toggle('playing', playing); }
    this.timeline.setTime(time, playing);
    if (this.step === 'sync') this.sync.renderFrames();
    if (this.marks.in !== null && this.marks.out === null) this.clips.renderPending(time);
    this.setRate(); this.remember();
  }

  // ---- moving through the match
  scrub(phase, time) {
    if (phase === 'start') { this.resume = this.playback.playing; this.playback.stopAt(time); }
    if (phase === 'move') this.playback.stopAt(time);
    if (phase === 'end' && this.resume) void this.playback.play();
  }
  dragMark(phase, edge, time) {
    if (phase === 'move') { this.playback.stopAt(time); this.setMarks({...this.marks, [edge]: time}); }
    const {in: start, out: end} = this.marks;
    if (phase === 'end' && start !== null && end !== null && end <= start) { notice('終了は開始より後にしてください。', {error: true, key: 'marks'}); this.setMarks({in: start, out: null}); }
  }
  stepFrames(frames) {
    if (this.playback.playing) this.playback.pause();
    const {source} = this.playback.master, frame = frameAt(source, this.playback.time);
    this.playback.stopAt(frame === null ? this.playback.time + frames / source.fps : timeOfFrame(source, frame + frames));
  }
  stepTime(direction, times = 1) { this.playback.seek(this.playback.time + direction * this.prefs.arrow * times); }
  selectCamera(index) { if (index < this.project.sources.length) { this.playback.select(index); this.remember(); this.refresh(); } }
  toggleCompare() {
    this.playback.setCompare(!this.playback.compare);
    if (this.step !== 'sync') this.setPreference('compare', this.playback.compare);
  }
  changeRate(direction) { this.setPreference('rate', RATES[clamp(RATES.indexOf(this.prefs.rate) + direction, 0, RATES.length - 1)]); }
  setSound(muted, volume) {
    this.playback.setSound(muted, volume); this.prefs.volume = volume; this.setPreference('muted', muted);
  }
  toggleFullscreen() { return document.fullscreenElement ? document.exitFullscreen() : document.documentElement.requestFullscreen(); }

  // ---- pictures
  buildViews() {
    const {sources} = this.project;
    this.playback.setViews(sources.map((source, index) => {
      const video = h('video', {playsInline: true}), still = h('canvas', {hidden: true});
      const caption = h('span', {className: 'caption'}), message = h('p', {className: 'missing'});
      const picture = h('div', {className: 'picture'}, video, still, h('span', {className: 'camera-name'}, source.camera_id), caption, message);
      picture.style.setProperty('--ratio', source.width / source.height);
      const root = h('figure', {className: 'view', hidden: true, dataset: {camera: source.camera_id}}, h('div', {className: 'cell'}, picture));
      $('viewers').append(root); this.zoomable(picture, [video, still], index);
      $('cameras').insertBefore(h('button', {type: 'button', dataset: {camera: index}, title: `${source.camera_id} を大きく見る（${index + 1}）`, onclick: () => this.selectCamera(index)}, source.camera_id), $('compare'));
      return new CameraView(index, source, {root, video, still, caption, notice: message}, this.playback.viewHooks());
    }));
    $('viewers').style.setProperty('--columns', Math.ceil(Math.sqrt(sources.length)));
  }
  zoomable(picture, layers, index) {
    const whole = {scale: 1, offsetX: 0, offsetY: 0};
    let zoom = whole;
    const draw = next => {
      zoom = next; picture.classList.toggle('zoomed', zoom.scale > 1);
      for (const layer of layers) layer.style.transform = `translate(${zoom.offsetX * 100}%, ${zoom.offsetY * 100}%) scale(${zoom.scale})`;
    };
    picture.addEventListener('wheel', event => {
      event.preventDefault();
      const {left, top, width, height} = picture.getBoundingClientRect(), pixels = event.deltaMode === 1 ? 32 : 1;
      draw(zoomPicture(zoom, Math.exp(-clamp(event.deltaY * pixels, -300, 300) * 0.002), (event.clientX - left) / width, (event.clientY - top) / height));
    }, {passive: false});
    let from = null;
    picture.addEventListener('pointerdown', event => {
      if (event.button !== 0) return;
      picture.setPointerCapture(event.pointerId); from = {x: event.clientX, y: event.clientY, zoom, moved: false};
    });
    picture.addEventListener('pointermove', event => {
      if (!from) return;
      const {width, height} = picture.getBoundingClientRect(), dx = event.clientX - from.x, dy = event.clientY - from.y;
      from.moved ||= Math.hypot(dx, dy) > 4;
      if (from.moved) draw(panPicture(from.zoom, dx / width, dy / height));
    });
    picture.addEventListener('pointercancel', () => { from = null; });
    picture.addEventListener('pointerup', () => {
      const clicked = from && !from.moved; from = null;
      if (!clicked) return;
      if (index !== this.playback.selected) this.selectCamera(index); else this.playback.toggle();
    });
    picture.addEventListener('dblclick', () => draw(whole));
  }

  // ---- sound pictures arrive while the recordings are being read
  async readSound() {
    const state = await this.api.json('audio');
    if (!state) return;
    for (const [index, camera] of state.cameras.entries()) {
      if (camera.status === 'failed' && !this.sound.tracks[index] && !this.silent?.has(index)) {
        (this.silent ??= new Set()).add(index); notice(`${camera.camera_id} の音声を読めません: ${camera.message}`, {error: true});
      }
      if (camera.status !== 'ready' || this.sound.tracks[index]) continue;
      const bytes = new Uint8Array(await (await this.api.request(`audio/${index}`)).arrayBuffer());
      this.sound.add(index, bytes, state.rate, state.db_per_step); this.timeline.redraw();
    }
    const reading = state.cameras.find(camera => camera.status === 'reading'), left = state.cameras.filter(camera => ['waiting', 'reading'].includes(camera.status)).length;
    this.hearing = left > 0;
    $('sound-state').textContent = left ? `音の波形を準備中（残り${left}台${reading ? `・${reading.camera_id} ${Math.round(100 * reading.progress)}%` : ''}）` : '';
    if (left) setTimeout(() => this.readSound().catch(() => setTimeout(() => this.readSound().catch(report), RETRY_MS * 3)), SOUND_POLL_MS);
  }

  // ---- buttons and keys
  listen() {
    const {playback} = this;
    for (const tab of $('steps').children) on(tab, () => this.enterStep(tab.dataset.step));
    on($('undo'), () => this.undo()); on($('redo'), () => this.revert('redo'));
    on($('play'), () => playback.toggle());
    on($('frame-back'), () => this.stepFrames(-1)); on($('frame-forward'), () => this.stepFrames(1));
    for (const rate of RATES) $('rates').append(h('button', {type: 'button', dataset: {rate}, title: `${rate}倍で再生`, onclick: () => this.setPreference('rate', rate)}, String(rate)));
    on($('arrow'), () => this.setPreference('arrow', Number($('arrow').value)), 'change');
    on($('compare'), () => this.toggleCompare());
    on($('mute'), () => this.setSound(!this.prefs.muted, this.prefs.volume));
    on($('volume'), () => this.setSound(false, $('volume').valueAsNumber), 'input');
    on($('fullscreen'), () => this.toggleFullscreen());
    on($('zoom-in'), () => this.timeline.zoom(0.5)); on($('zoom-out'), () => this.timeline.zoom(2)); on($('fit'), () => this.timeline.fit());
    on($('time'), () => {
      const time = parseClock($('time').value);
      if (time === null) { $('time').value = clock(playback.time); throw new Error('時刻は 14:07 や 1:02:03.5 の形で入れてください。'); }
      playback.stopAt(time);
    }, 'change');
    on($('help-open'), () => $('help').showModal()); on($('help-close'), () => $('help').close());
    // A button that was clicked must not keep the keyboard, or Space would press it again.
    document.addEventListener('mousedown', event => {
      if (!event.target.closest('button, summary')) return;
      event.preventDefault(); document.activeElement?.blur();
    });
    document.addEventListener('change', event => {
      if (event.target.matches('select, [type=checkbox], [type=radio], [type=range]') && !event.target.matches(':focus-visible')) event.target.blur();
    });
    // What a heading unfolds is brought into view, down to its last button.
    for (const details of document.querySelectorAll('aside details')) on(details, () => { if (details.open) details.scrollIntoView({block: 'nearest'}); }, 'toggle');
    document.addEventListener('focusin', event => { if (event.target.matches('input')) this.typedFrom = event.target.value; });
    document.addEventListener('keydown', event => {
      const action = this.keyAction(event);
      if (!action) return;
      event.preventDefault();
      Promise.resolve().then(action).catch(report);
    });
    document.addEventListener('visibilitychange', () => { if (!document.hidden && !playback.playing) playback.showPaused(); });
    addEventListener('pagehide', () => this.storePlace());
    addEventListener('beforeunload', event => { if (this.saving || this.sync.draft) event.preventDefault(); });
  }

  // What a key does, or null when it belongs to the browser or to the field being typed in.
  keyAction(event) {
    const {target, code, shiftKey: shift} = event, {playback, clips, scoring, sync, step} = this;
    if (event.isComposing || event.altKey || document.querySelector('dialog[open]')) return null;
    // With a Japanese input method on, some browsers name the key only by its position.
    const key = (event.key === 'Process' ? code.replace('Space', ' ').replace(/^(Key|Digit)/, '') : event.key).toLowerCase();
    if (target.matches('input:not([type=checkbox], [type=radio]), textarea, select')) {
      if (key === 'escape') return () => {
        if (target.matches('input:not([type=range])')) target.value = this.typedFrom;
        target.blur(); scoring.closeReason();
      };
      return key === 'enter' && target.matches('input') && !target.form ? () => target.blur() : null;
    }
    if (event.ctrlKey || event.metaKey) {
      return key === 'y' || (key === 'z' && shift) ? () => this.revert('redo') : key === 'z' ? () => this.undo() : null;
    }
    if (target.matches(':is(button, summary, input):focus-visible') && [' ', 'enter'].includes(key)) return null;
    if (target.matches('[type=radio]') && key.startsWith('arrow')) return null;

    const frames = {Comma: -1, Period: 1}[code];
    if (frames) return shift && step === 'sync' ? () => sync.nudge(playback.selected, frames) : () => this.stepFrames(frames);
    if (key === 'arrowleft' || key === 'arrowright') return () => this.stepTime(key === 'arrowleft' ? -1 : 1, shift ? 10 : 1);
    const digit = Number(code.match(/^(?:Digit|Numpad)(\d)$/)?.[1] ?? NaN);
    const once = Number.isInteger(digit)
      ? shift ? STEPS[digit - 1] && (() => this.enterStep(STEPS[digit - 1])) : digit ? () => this.selectCamera(digit - 1) : () => this.toggleCompare()
      : {
        ' ': () => playback.toggle(), enter: () => shift ? clips.playTail() : clips.play(), r: () => clips.repeat(),
        arrowup: () => clips.move(-1), arrowdown: () => clips.move(1), n: () => sync.nextHit(shift ? -1 : 1),
        '[': () => this.changeRate(-1), ']': () => this.changeRate(1), m: () => this.setSound(!this.prefs.muted, this.prefs.volume),
        '+': () => this.timeline.zoom(0.5), '=': () => this.timeline.zoom(0.5), '-': () => this.timeline.zoom(2),
        f: () => this.toggleFullscreen(), '?': () => $('help').showModal(), escape: () => scoring.closeReason(),
        ...(!this.project.read_only && {
          segment: {i: () => shift ? clips.moveEdgeHere('start') : clips.mark('in'), o: () => shift ? clips.moveEdgeHere('end') : clips.mark('out'),
            c: () => clips.create(), delete: () => clips.remove()},
          score: {a: () => scoring.record('A'), b: () => scoring.record('B'), x: () => scoring.openReason('not_point')},
        }[step]),
      }[key];
    return once ? (event.repeat ? () => {} : once) : null;
  }
}

async function start() {
  clearTimeout(window.patience); // every file of the page has arrived
  const project = await new Api(() => {}).project();
  if (!project.session) throw new Error('起動中のサーバーが前の版のままです。');
  const studio = new Studio(project);
  document.title = `${project.match_id} の注釈`; $('match-name').textContent = project.match_id; $('match-name').title = project.match_path;
  document.body.classList.toggle('read-only', project.read_only); $('starting').remove();
  studio.sync.announce(await studio.api.json('startup-notice'));
  await studio.jobs.resume(); await studio.readSound();
}
start().catch(error => {
  if ($('starting')) $('starting').textContent = `画面を開けませんでした（${error.message}）起動した端末で Ctrl+C を押し、同じコマンドでもう一度起動してください。`;
  else report(error);
});
