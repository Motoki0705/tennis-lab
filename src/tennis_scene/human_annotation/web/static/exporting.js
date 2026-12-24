// Background jobs and step 4: write the clips as synchronized videos.
import {duration, ordered} from './core.js';
import {$, ask, h, notice, on} from './ui.js';

const POLL_MS = 500, RECHECK_MS = 1200;
const STATE = {exported: '書き出し済み', unexported: 'まだ', incomplete: '不完全', conflict: '内容が変わった', invalid: '読めない'};

export class Jobs {
  constructor(app) { this.app = app; this.job = {status: 'idle'}; }
  get running() { return this.job.status === 'running'; }
  async start(body) {
    await this.app.sync.flush();
    this.job = await this.app.api.json('jobs', {revision: this.app.project.revision, ...body});
    this.began = null; this.app.jobChanged(this.job, false); this.later();
  }
  // A job may have been started before the page was opened.
  async resume() {
    this.job = await this.app.api.json('jobs'); this.app.jobChanged(this.job, false);
    if (this.running) this.later();
  }
  async cancel() { this.job = await this.app.api.json('jobs/cancel', {}); this.app.jobChanged(this.job, false); }
  later() { clearTimeout(this.timer); this.timer = setTimeout(() => this.poll().catch(() => this.later()), POLL_MS); }
  async poll() {
    const before = this.job;
    this.job = await this.app.api.json('jobs');
    if (this.job.batch_frames_completed && !this.began) this.began = {at: performance.now(), frames: this.job.batch_frames_completed};
    this.app.jobChanged(this.job, before.status === 'running' && !this.running);
    if (this.running) this.later();
  }
  // Seconds left, once enough frames have been written to tell.
  get remaining() {
    const {batch_frames_completed: done, batch_frames_total: total} = this.job;
    if (!this.began || done - this.began.frames < 60) return null;
    return (performance.now() - this.began.at) / 1000 / (done - this.began.frames) * (total - done);
  }
}

export class ExportPanel {
  constructor(app) {
    this.app = app; this.states = new Map();
    on($('export-pending'), () => this.app.jobs.start({kind: 'export', clip_names: this.names('unexported')}));
    on($('export-replace'), () => this.replace(this.names('conflict', 'incomplete', 'invalid')));
    on($('export-one'), () => {
      const {name} = this.app.clip;
      return this.states.get(name)?.state === 'unexported' ? this.app.jobs.start({kind: 'export', clip_names: [name]}) : this.replace([name]);
    });
    on($('cancel-job'), () => this.app.jobs.cancel());
  }
  // Clips in these states that every camera covers; the others are listed, never skipped quietly.
  names(...states) {
    return ordered(this.app.project.clips).map(clip => clip.name)
      .filter(name => states.includes(this.states.get(name)?.state) && !this.blocked(name));
  }
  blocked(name) { return (this.app.problems.get(name) ?? []).some(problem => problem.includes('映っていない')); }
  async replace(names) {
    if (await ask({title: `${names.length}件の動画を作り直します`, lines: [names.join('、'), '今ある動画は、新しい動画ができたところで置き換わります。'], accept: '作り直す', danger: true})) {
      await this.app.jobs.start({kind: 'export', clip_names: names, overwrite: true});
    }
  }
  // The files are compared after edits have settled, not for every key press.
  recheck(delay = RECHECK_MS) {
    clearTimeout(this.timer);
    this.timer = setTimeout(async () => {
      const {revision} = this.app.project;
      try {
        const catalog = await this.app.api.json(`review?revision=${revision}`);
        if (revision !== this.app.project.revision) return;
        this.catalog = catalog; this.states = new Map(catalog.clips.map(clip => [clip.name, clip]));
        this.app.refresh();
      } catch (error) {
        if (error.status !== 409) notice(`書き出し済みの動画を確認できません（${error.message}）`, {error: true, key: 'catalog'});
      }
    }, delay);
  }
  rowDetail(clip) {
    const state = this.states.get(clip.name)?.state;
    if (this.blocked(clip.name)) return h('span', {className: 'detail'}, h('em', {}, '書き出せない'));
    return h('span', {className: 'detail'}, h('i', {className: `state-${state}`}, state ? STATE[state] : '確認中'));
  }
  render() {
    const {project, clip, jobs} = this.app, {running, job} = jobs, count = (...states) => this.names(...states).length;
    const done = project.clips.filter(item => this.states.get(item.name)?.state === 'exported').length;
    const pending = count('unexported'), changed = count('conflict', 'incomplete', 'invalid');
    const blocked = project.clips.filter(item => this.blocked(item.name));
    $('export-done').textContent = `${done} / ${project.clips.length} 件`;
    $('export-pending').textContent = pending ? `まだの ${pending} 件を書き出す` : project.clips.length ? 'まだのクリップはありません' : '先にクリップを作ります';
    $('export-pending').disabled = running || !pending;
    $('export-replace').hidden = !changed; $('export-replace').disabled = running;
    $('export-replace').textContent = `内容が変わった ${changed} 件を作り直す`;
    $('export-blocked').hidden = !blocked.length;
    $('export-blocked').textContent = `${blocked.map(item => item.name).join('、')} は、映っていないカメラがあるため書き出せません。区間を直してください。`;
    const exporting = running && job.kind === 'export';
    $('job').hidden = !exporting;
    if (exporting) {
      $('job-text').textContent = job.clip ? `${job.clip}（${job.completed + 1} / ${job.total}件目）` : job.message;
      $('job-progress').max = job.batch_frames_total || 1; $('job-progress').value = job.batch_frames_completed || 0;
      $('job-remaining').textContent = jobs.remaining === null ? '残り時間を計算中' : `残り 約${duration(jobs.remaining)}`;
    }
    $('export-one').hidden = !clip || project.read_only; $('export-one').disabled = running || !clip || this.blocked(clip.name);
    this.drawDetail(clip);
  }
  drawDetail(clip) {
    const record = clip && this.states.get(clip.name), box = $('export-detail');
    box.hidden = !record;
    if (!record) return;
    const lines = [h('h3', {}, `${clip.name}`), h('p', {}, record.reason)];
    if (record.export) {
      const {width, height, fps, num_frames: frames, cameras} = record.export;
      lines.push(h('p', {}, `${width}×${height} · ${fps.toFixed(2)} fps · ${frames} コマ`));
      lines.push(h('details', {}, h('summary', {}, '元の動画で使ったコマ'), ...cameras.map(camera => h('p', {},
        `${camera.camera_id}: ${camera.source_frame_start}–${camera.source_frame_end}${camera.letterbox ? '（余白あり）' : ''}`)), h('p', {className: 'path'}, record.manifest_path)));
    }
    const open = box.querySelector('details')?.open;
    box.replaceChildren(...lines);
    if (open && box.querySelector('details')) box.querySelector('details').open = true;
  }
  finished(job) {
    if (job.status === 'done') notice(`${job.completed}件を書き出しました。${job.skipped.length ? `${job.skipped.length}件は同じ内容がすでにありました。` : ''}`);
    if (job.status === 'cancelled') notice(`書き出しを止めました。${job.completed}件は完成しています。`);
    if (job.status === 'failed') notice(`書き出しに失敗しました: ${job.message}`, {error: true});
    this.recheck(0);
  }
}
