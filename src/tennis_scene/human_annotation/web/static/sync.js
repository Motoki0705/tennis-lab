// Step 1: bring all cameras onto one clock, by sound first and then by eye.
import {clock, frameAt, withOffsets} from './core.js';
import {$, h, notice, on} from './ui.js';

const SAVE_AFTER_MS = 700; // several presses in a row become one saved change
const QUALITY = {
  reference: ['基準', ''], clear: ['はっきり一致', 'good'], weak: ['弱い一致・要確認', 'warn'],
  none: ['一致する音なし・手動で', 'bad'], silent: ['音声なし・手動で', 'bad'],
};
const seconds = value => `${value < 0 ? '−' : '+'}${Math.abs(value).toFixed(3)}秒`;

export class SyncPanel {
  constructor(app) {
    this.app = app; this.draft = null; this.proposal = null;
    on($('audio-sync'), () => this.app.jobs.start({kind: 'sync', reference: this.app.reference}));
    on($('cancel-sync'), () => this.app.jobs.cancel());
    on($('next-hit'), () => this.nextHit(1)); on($('previous-hit'), () => this.nextHit(-1));
    on($('apply-proposal'), () => this.applyProposal());
    on($('drop-proposal'), () => { this.proposal = null; this.render(); });
  }
  // What the screen shows: the saved project, or the adjustment that is about to be saved.
  get shown() { return this.draft ? withOffsets(this.app.project, this.draft) : this.app.project; }

  build(project) {
    this.rows = project.sources.map((source, index) => {
      const offset = h('input', {type: 'number', step: '0.001', ariaLabel: `${source.camera_id} の時差（秒）`, disabled: project.read_only});
      on(offset, () => {
        if (!Number.isFinite(offset.valueAsNumber)) throw new Error('時差は数値で入れてください。');
        this.set(index, offset.valueAsNumber);
      }, 'change');
      const frame = h('output', {}), reference = h('input', {type: 'radio', name: 'reference', ariaLabel: `${source.camera_id} を基準にする`});
      on(reference, () => this.app.setReference(index), 'change');
      const row = h('tr', {dataset: {camera: source.camera_id}}, h('td', {}, reference), h('th', {scope: 'row'}, source.camera_id), h('td', {}, offset), h('td', {}, frame));
      $('camera-rows').append(row);
      const button = (label, frames, title) => {
        const element = h('button', {type: 'button', title}, label);
        on(element, () => this.nudge(index, frames));
        return element;
      };
      const tools = h('div', {className: 'nudge'},
        button('−1秒', -Math.round(source.fps), 'この映像だけ1秒戻す'), button('−10', -10, 'この映像だけ10コマ戻す'), button('◀ 1コマ', -1, 'この映像だけ1コマ戻す'),
        button('1コマ ▶', 1, 'この映像だけ1コマ進める'), button('+10', 10, 'この映像だけ10コマ進める'), button('+1秒', Math.round(source.fps), 'この映像だけ1秒進める'));
      const fixed = h('p', {className: 'nudge'}, h('span', {}, '基準のカメラ'), h('span', {}, '（動かしません）'));
      this.app.playback.views[index].root.append(tools, fixed);
      return {row, offset, frame, reference, tools, fixed};
    });
  }

  // How the first offsets were chosen: {message, warning} or null. Told until they have been replaced.
  announce(startup) {
    this.startup = startup;
    $('startup-notice').textContent = startup?.message ?? ''; $('startup-notice').classList.toggle('warn', Boolean(startup?.warning));
    this.render();
  }

  // ---- moving one camera against the others
  nudge(camera, frames) {
    if (camera === this.app.reference) {
      notice(`${this.app.project.sources[camera].camera_id} は基準なので動かしません。ほかのカメラを選んでください。`, {key: 'reference'}); return;
    }
    const {sources} = this.shown;
    this.set(camera, sources[camera].offset_sec + frames / sources[camera].fps);
  }
  set(camera, offset, save = true) {
    this.draft ??= this.app.project.sources.map(source => source.offset_sec);
    this.draft[camera] = offset;
    clearTimeout(this.timer);
    if (save) this.timer = setTimeout(() => this.flush().catch(error => notice(error.message, {error: true})), SAVE_AFTER_MS);
    this.app.offsetsMoved();
  }
  drag(phase, camera, delta) {
    if (phase === 'cancel') { this.draft = null; this.app.offsetsMoved(); return; }
    if (this.app.playback.playing) this.app.playback.pause();
    this.set(camera, this.app.project.sources[camera].offset_sec + delta, phase === 'end');
  }
  // Save a pending adjustment now; every other edit waits for it.
  async flush() {
    clearTimeout(this.timer);
    if (!this.draft) return;
    const offsets = this.draft;
    try { await this.app.edit(() => ({action: 'offsets', offsets_sec: offsets}), {offsets: true}); }
    finally { if (this.draft === offsets) { this.draft = null; this.app.offsetsMoved(); } }
  }

  // Whether there was a hit to go to; if not, the person has been told why.
  nextHit(direction) {
    const {playback, sound, timeline} = this.app, project = this.shown, [start, end] = project.common;
    const inside = playback.time >= start && playback.time <= end;
    const from = inside || end <= start ? playback.time : direction > 0 ? start : end;
    const time = sound.nextHit(project, from, direction);
    if (time === null) {
      notice(!sound.empty ? 'この先に打球の音は見つかりません。' : this.app.hearing ? '音声の読み取りがまだ終わっていません。'
        : project.read_only ? '見るだけの画面では音を読み取らないため、打球の音へは移動できません。' : 'どの動画にも使える音声がないため、打球の音へは移動できません。', {key: 'hit'});
      return false;
    }
    playback.stopAt(time);
    if (this.app.step === 'sync') timeline.setView(time - 3, 6);
    return true;
  }

  // ---- result of the sound comparison
  jobChanged(job, finished) {
    if (finished && job.status === 'done') this.proposal = job;
    if (finished && job.status === 'failed') notice(`音で合わせられませんでした: ${job.message}`, {error: true});
    const running = job.kind === 'sync' && job.status === 'running';
    $('sync-job').hidden = !running; $('audio-sync').disabled = this.app.jobs.running;
    if (running) { $('sync-job-text').textContent = job.message; $('sync-job-progress').value = job.fraction ?? 0; }
  }
  async applyProposal() {
    const {offsets_sec: offsets, revision} = this.proposal;
    if (revision !== this.app.project.revision) throw new Error('計算したあとに編集されています。もう一度「音で自動的に合わせる」を押してください。');
    this.proposal = null; this.draft = null; clearTimeout(this.timer);
    await this.app.edit(() => ({action: 'offsets', offsets_sec: offsets}), {offsets: true});
    const atHit = this.nextHit(1);
    notice(`時差を保存しました。${atHit ? '打球の瞬間を表示しています。' : ''}どのカメラも同じ瞬間か確かめてください。`);
  }

  render() {
    const {project, reference, playback} = this.app, {sources} = this.shown, {proposal} = this;
    this.rows.forEach((row, index) => {
      if (document.activeElement !== row.offset) row.offset.value = sources[index].offset_sec.toFixed(3);
      row.reference.checked = index === reference;
      const adjusting = this.app.step === 'sync' && !project.read_only;
      row.tools.hidden = !adjusting || index === reference; row.fixed.hidden = !adjusting || index !== reference;
      row.row.classList.toggle('selected', index === playback.selected);
    });
    $('startup-notice').hidden = !this.startup || (this.startup.warning ? sources.some(source => source.offset_sec !== 0) : project.revision > 0);
    $('proposal').hidden = !proposal;
    if (proposal) {
      $('proposal-rows').replaceChildren(...proposal.offsets_sec.map((offset, index) => {
        const [label, kind] = QUALITY[proposal.qualities[index]];
        return h('tr', {}, h('th', {scope: 'row'}, sources[index].camera_id), h('td', {}, seconds(offset)), h('td', {className: kind}, label));
      }));
      $('apply-proposal').disabled = !proposal.qualities.some(quality => quality === 'clear' || quality === 'weak');
    }
    this.renderFrames();
  }
  renderFrames() {
    const {time, playing} = this.app.playback;
    this.shown.sources.forEach((source, index) => {
      const frame = frameAt(source, time), {row, frame: output} = this.rows[index];
      row.classList.toggle('unavailable', frame === null);
      output.textContent = frame === null ? '映像なし' : `${clock(time + source.offset_sec)}${playing ? '' : ` · ${frame}`}`;
    });
  }
}
