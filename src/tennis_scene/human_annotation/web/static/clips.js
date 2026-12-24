// Step 2: cut rallies. The clip list is shared with the scoring and export steps.
import {clamp, clock, duration, ordered, parseClock, placeIn} from './core.js';
import {$, h, notice, on} from './ui.js';

export class ClipPanel {
  constructor(app) {
    this.app = app;
    on($('mark-in'), () => this.mark('in')); on($('mark-out'), () => this.mark('out'));
    on($('create'), () => this.create()); on($('clear-marks'), () => this.app.setMarks({in: null, out: null}));
    on($('auto-add'), () => this.app.setPreference('autoAdd', $('auto-add').checked), 'change');
    on($('lead'), () => this.app.setPreference('lead', Number($('lead').value)), 'change');
    on($('gap-rate'), () => this.app.setPreference('gapRate', Number($('gap-rate').value)), 'change');
    on($('play-clip'), () => this.play()); on($('play-tail'), () => this.playTail());
    on($('repeat-clip'), () => this.repeat()); on($('delete-clip'), () => this.remove());
    on($('close-clip'), () => this.app.select(null));
    on($('clip-name'), () => this.rename($('clip-name').value.trim()), 'change');
    for (const edge of ['start', 'end']) {
      on($(`clip-${edge}`), () => {
        const time = parseClock($(`clip-${edge}`).value);
        if (time === null) { this.render(); throw new Error('時刻は 12:34.5 の形で入れてください。'); }
        return this.resize(edge, () => time);
      }, 'change');
      on($(`clip-${edge}-here`), () => this.moveEdgeHere(edge));
      for (const button of document.querySelectorAll(`[data-trim="${edge}"]`)) {
        on(button, () => this.trim(edge, Number(button.dataset.frames)));
      }
    }
  }
  get clip() { return this.app.clip; }

  // ---- marks and new clips
  mark(edge) {
    const {playback, prefs, project} = this.app, marks = {...this.app.marks};
    // While playing, the serve has usually begun before the key is pressed.
    const back = edge === 'in' && playback.playing ? prefs.lead : 0;
    marks[edge] = clamp(playback.time - back, ...project.extent);
    if (edge === 'in' && marks.out !== null && marks.out <= marks.in) marks.out = null;
    if (edge === 'out' && marks.in === null) throw new Error('先に I で開始を決めてください。');
    if (edge === 'out' && marks.out <= marks.in) throw new Error('終了は開始より後にしてください。');
    this.app.setMarks(marks);
    return edge === 'out' && prefs.autoAdd ? this.create() : undefined;
  }
  async create() {
    const {in: start, out: end} = this.app.marks;
    if (start === null || end === null || end <= start) throw new Error('I で開始、O で終了を決めてください。');
    this.app.setMarks({in: null, out: null});
    let saved = false;
    try { saved = await this.app.edit(() => ({action: 'create', start_sec: start, end_sec: end})); }
    finally { if (!saved && this.app.marks.in === null) this.app.setMarks({in: start, out: end}); }
    if (!saved) return;
    const clip = this.app.project.clips.at(-1), problems = this.app.problems.get(clip.name);
    this.app.select(clip.name, {seek: false, reveal: false});
    notice(problems ? `${clip.name} を追加しました。${problems.join('。')}。` : `${clip.name} を追加しました（${duration(end - start)}）`,
      {key: 'clip', error: Boolean(problems), action: {label: '取り消す', run: () => this.app.undo()}});
  }

  // ---- selected clip
  play() {
    if (!this.clip) return;
    this.app.repeating = false; this.app.playClip(this.clip);
  }
  // Enough to hear whether the last ball is inside.
  playTail() {
    if (!this.clip) return;
    this.app.repeating = false;
    this.app.playback.playRange(Math.max(this.clip.start_sec, this.clip.end_sec - 2), this.clip.end_sec);
  }
  repeat() {
    if (!this.clip) return;
    this.app.repeating = !this.app.repeating;
    if (this.app.repeating) this.app.playClip(this.clip); else if (this.app.playback.playing) this.app.playback.pause();
    this.app.refresh();
  }
  // `next` is computed from the latest saved clip, so repeated presses add up.
  async resize(edge, next) {
    const {name} = this.clip, shortest = 1 / this.app.playback.master.source.fps;
    let time;
    await this.app.edit(project => {
      const {start_sec: start, end_sec: end} = project.clips.find(clip => clip.name === name);
      time = next(edge === 'start' ? start : end);
      if (edge === 'start' ? time > end - shortest : time < start + shortest) throw new Error('開始は終了より前にしてください。');
      return {action: 'update', name, start_sec: edge === 'start' ? time : start, end_sec: edge === 'start' ? end : time};
    });
    return time;
  }
  moveEdgeHere(edge) {
    if (!this.clip) throw new Error('先に直したいクリップを選んでください。');
    return this.resize(edge, () => this.app.playback.time);
  }
  async trim(edge, frames) {
    const {source} = this.app.playback.master, {name} = this.clip;
    this.app.repeating = false;
    if (this.app.playback.playing) this.app.playback.pause();
    const time = await this.resize(edge, current => current + frames / source.fps);
    if (this.app.clip?.name === name) this.app.playback.stopAt(shownEdge(source, edge, time));
  }
  drag(phase, name, edge, time) {
    const {playback} = this.app;
    if (this.app.selected !== name) this.app.select(name, {seek: false, reveal: false});
    if (phase === 'move') playback.stopAt(shownEdge(playback.master.source, edge, time));
    if (phase === 'end') this.resize(edge, () => time).catch(error => notice(error.message, {error: true}));
  }
  async rename(name) {
    const old = this.clip.name;
    if (!name || name === old) { this.render(); return; }
    try {
      await this.app.edit(project => {
        const clip = project.clips.find(item => item.name === old);
        return {action: 'update', name: old, new_name: name, start_sec: clip.start_sec, end_sec: clip.end_sec};
      }, {accepted: () => { this.app.selected = name; }});
    } catch (error) { this.app.selected = old; this.render(); throw error; }
  }
  async remove() {
    if (!this.clip) return;
    const {name} = this.clip, list = ordered(this.app.project.clips), at = list.findIndex(clip => clip.name === name);
    const next = (list[at + 1] ?? list[at - 1])?.name ?? null;
    if (!await this.app.edit(() => ({action: 'delete', name}))) return;
    this.app.select(next, {seek: false});
    notice(`${name} を削除しました`, {key: 'clip', action: {label: '取り消す', run: () => this.app.undo()}});
  }
  move(direction) {
    const list = ordered(this.app.project.clips);
    if (!list.length) return;
    const at = list.findIndex(clip => clip.name === this.app.selected);
    // Without a selection, start from the clips around the playhead.
    const near = direction > 0 ? list.findIndex(clip => clip.start_sec >= this.app.playback.time) : list.findLastIndex(clip => clip.start_sec < this.app.playback.time);
    const next = at < 0 ? list[near < 0 ? (direction > 0 ? list.length - 1 : 0) : near] : list[clamp(at + direction, 0, list.length - 1)];
    this.app.select(next.name, {play: this.app.step === 'score' && this.app.prefs.autoNext});
  }

  // ---- drawing
  render() {
    const {project, marks, prefs, step} = this.app, {clip} = this;
    $('in-time').textContent = marks.in === null ? '—' : clock(marks.in);
    if (marks.out !== null) $('out-time').textContent = clock(marks.out);
    else if (marks.in !== null) this.renderPending(this.app.playback.time); else $('out-time').textContent = '—';
    $('mark-in').classList.toggle('set', marks.in !== null);
    $('mark-row').classList.toggle('waiting', marks.in !== null && marks.out === null);
    $('create').disabled = marks.in === null || marks.out === null;
    $('clear-marks').disabled = marks.in === null && marks.out === null;
    $('auto-add').checked = prefs.autoAdd; $('lead').value = prefs.lead; $('gap-rate').value = prefs.gapRate;
    $('clip-editor').hidden = step !== 'segment' || !clip;
    if (clip) {
      $('clip-title').textContent = `${placeIn(project.clips, clip.name)} ${duration(clip.end_sec - clip.start_sec)}`;
      const problems = this.app.problems.get(clip.name) ?? [];
      $('clip-problems').textContent = problems.join('。'); $('clip-problems').hidden = !problems.length;
      for (const [id, value] of [['clip-start', clock(clip.start_sec, 3)], ['clip-end', clock(clip.end_sec, 3)], ['clip-name', clip.name]]) {
        if (document.activeElement !== $(id)) $(id).value = value;
        $(id).disabled = project.read_only;
      }
    }
    $('repeat-clip').setAttribute('aria-pressed', this.app.repeating);
    this.renderList();
  }
  // The length so far, until the end is marked.
  renderPending(time) { $('out-time').textContent = time > this.app.marks.in ? `いま ${duration(time - this.app.marks.in)}` : '—'; }
  renderList() {
    const {project, problems, selected, step} = this.app, clips = ordered(project.clips);
    const total = clips.reduce((sum, clip) => sum + clip.end_sec - clip.start_sec, 0);
    $('count').textContent = clips.length ? `${clips.length}件 · 合計 ${duration(total)}` : '';
    $('clips').replaceChildren(...clips.map(clip => h('button', {
      type: 'button', className: 'clip-row', classes: {active: clip.name === selected, problem: problems.has(clip.name)}, dataset: {clip: clip.name},
      ariaPressed: clip.name === selected, title: [clip.name, ...(problems.get(clip.name) ?? [])].join('\n'),
      onclick: () => this.app.select(clip.name, {play: step === 'score' && this.app.prefs.autoNext}),
    }, h('span', {className: 'name'}, clip.name), h('span', {className: 'when'}, clock(clip.start_sec, 1)),
    h('span', {className: 'long'}, duration(clip.end_sec - clip.start_sec)), this.app.rowDetail(clip))));
    if (!clips.length) $('clips').append(h('p', {className: 'hint'}, 'まだクリップがありません。'));
    if (this.revealed !== selected) {
      this.revealed = selected;
      $('clips').querySelector('.active')?.scrollIntoView({block: 'nearest'});
    }
  }
}

// The end itself is not part of the clip, so its last picture is shown instead.
function shownEdge(source, edge, time) { return edge === 'start' ? time : time - 1 / source.fps; }
