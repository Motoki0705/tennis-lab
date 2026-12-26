// Step 3: who won each rally. One key records the point and moves to the next clip.
import {nextUndecided, ordered, placeIn} from './core.js';
import {$, h, notice, on} from './ui.js';

const STATUS = {unknown: 'わからない', not_point: 'ポイント外', multiple_points: '2ポイント以上'};
const REASONS = {
  not_point: ['レット・やり直し', 'フォルトのみ', '練習・試合外'],
  unknown: ['最後が映っていない', '判定が見えない'],
  multiple_points: ['2ポイント分が1つのクリップに入っている'],
};
const SIDES = ['A', 'B'], KEYS = ['sets', 'games', 'points'];
const FINISHED = '試合終了'; // the server's label for the count that ended the match

// The count a clip starts from: {source, count, points, server}, or null when a person has to enter it.
export function opening(project, clip) {
  const view = project.score_views[clip.name], {score} = clip;
  if (score?.before && !view.chain_broken) {
    return {source: score.before_source, count: score.before, points: view.before_points, server: score.server};
  }
  if (view.chain_available) return {source: 'chain', count: view.incoming, points: view.incoming.points_label, server: view.incoming.server};
  const earlier = ordered(project.clips).filter(other => other.start_sec < clip.start_sec);
  if (view.chain_broken || !earlier.every(other => other.score?.status === 'not_point')) return null;
  const zero = {games: [0, 0], points: [0, 0], ...(project.match.rules.type === 'tennis' && {sets: [0, 0]})};
  return {source: 'anchor', count: zero, points: '0–0', server: project.match.first_server};
}
// Why the count before a clip is not known: {gap, text}, where `gap` is the clip to decide first, if any.
export function whyUnknown(project, clip) {
  const earlier = ordered(project.clips).filter(other => other.start_sec < clip.start_sec);
  const gap = earlier.findLast(other => !other.score || other.score.status === 'auto') ?? null;
  if (gap) return {gap, text: `前の ${gap.name} がまだ決まっていません。先に入力すると、続きは自動で計算し直されます。`};
  const last = earlier.findLast(other => other.score.status !== 'not_point');
  return {gap, text: last && project.score_views[last.name].after?.points_label === FINISHED
    ? `前の ${last.name} で試合が終わっています。試合のあとの映像なら「ポイント外」にします。まだ続いているなら、途中の得点を直してください。`
    : '開始前のカウントがわかりません。「カウントを直す」で入力してください。'};
}
// One saved score. `changes` holds what the person decided; the rest continues what is known.
export function scoreOf(project, clip, changes) {
  const {score} = clip, start = changes.before ? null : opening(project, clip);
  const manual = score?.server_source === 'manual', decided = score && score.status in REASONS;
  const result = {status: 'confirmed', winner: null, note: decided ? '' : score?.note ?? '',
    server: manual ? score.server : null, server_source: manual ? 'manual' : 'auto', ...changes};
  if (result.status === 'not_point') { delete result.before; return {...result, before_source: 'chain'}; }
  if (changes.before) return {...result, before_source: 'anchor'};
  if (!start) throw new Error(whyUnknown(project, clip).text);
  const {sets, games, points} = start.count;
  return {...result, before_source: start.source, before: start.source === 'anchor' ? {games, points, ...(sets && {sets})} : null};
}

export class ScorePanel {
  constructor(app) {
    this.app = app;
    for (const side of SIDES) on($(`winner-${side.toLowerCase()}`), () => this.record(side));
    on($('previous-clip'), () => app.clips.move(-1)); on($('next-clip'), () => app.clips.move(1));
    on($('replay-clip'), () => app.clips.play());
    on($('auto-next'), () => app.setPreference('autoNext', $('auto-next').checked), 'change');
    for (const button of document.querySelectorAll('[data-status]')) on(button, () => this.openReason(button.dataset.status));
    on($('reason-form'), () => this.saveReason(), 'submit'); on($('reason-cancel'), () => this.closeReason());
    on($('score-form'), () => this.saveFix(), 'submit'); on($('score-clear'), () => this.clear());
    on($('before-chain'), () => this.toggleFix(), 'change'); on($('before-typed'), () => this.toggleFix(), 'change');
    on($('score-to-gap'), () => app.select(this.gap.name, {play: app.prefs.autoNext}));
    on($('score-continue'), () => this.continueChain());
    on($('match-type'), () => this.toggleRules(), 'change'); on($('match-form'), () => this.saveMatch(), 'submit');
    on($('score-csv-download'), () => this.download()); on($('score-csv-form'), () => this.upload(), 'submit');
  }
  get clip() { return this.app.clip; }
  firstUndecided() { return ordered(this.app.project.clips).find(clip => !clip.score || clip.score.status === 'auto') ?? null; }
  side(side) {
    const name = this.app.project.match?.sides[side];
    return !name || name === side ? side : name;
  }

  // ---- deciding
  // The next clip opens as soon as the change is accepted; saving continues behind it.
  async save(changes) {
    const {name, score} = this.clip, correction = score && score.status !== 'auto';
    this.closeReason();
    const build = project => ({action: 'set_score', name, score: scoreOf(project, project.clips.find(clip => clip.name === name), changes)});
    const saved = await this.app.edit(build, {accepted: () => { if (!correction) this.advance(name); }, failedAt: name});
    if (!saved) return;
    const {after} = this.app.project.score_views[name];
    const result = after ? ` → ${countText(after)}` : '', rest = correction ? '（修正しました）' : this.firstUndecided() ? '' : '。これで全部です。次は「4 書き出し」へ進めます。';
    notice(`${name}: ${changes.winner ? `${this.side(changes.winner)} の得点` : STATUS[changes.status]}${result}${rest}`,
      {key: 'score', action: {label: '取り消す', run: async () => { await this.app.undo(); this.app.select(name); }}});
  }
  advance(name) {
    const next = nextUndecided(this.app.project.clips, name);
    if (next) this.app.select(next.name, {play: this.app.prefs.autoNext});
  }
  record(winner) {
    if (!this.clip || !this.app.project.match) return undefined;
    return this.save({status: 'confirmed', winner});
  }
  async clear() {
    const {name} = this.clip;
    if (await this.app.edit(() => ({action: 'set_score', name, score: null}))) notice(`${name} のカウントを消しました`, {key: 'score', action: {label: '取り消す', run: () => this.app.undo()}});
  }
  // The clip lost its connection, but the count before it is known again.
  continueChain() {
    const {score} = this.clip, {incoming} = this.app.project.score_views[this.clip.name];
    const {sets, games, points} = incoming;
    return this.save({status: score.status, winner: score.winner, note: score.note, before: {games, points, ...(sets && {sets})}});
  }

  // ---- clips that are not one point
  openReason(status) {
    if (!this.clip || !this.app.project.match) return;
    this.reason = status;
    $('reason-title').textContent = {not_point: 'ポイント外の理由', unknown: 'わからない理由', multiple_points: 'どう入っているか'}[status];
    $('reason-choices').replaceChildren(...REASONS[status].map(text => {
      const choice = h('button', {type: 'button'}, text);
      on(choice, () => { $('reason-note').value = text; return this.saveReason(); });
      return choice;
    }));
    $('reason-note').value = this.clip.score?.status === status ? this.clip.score.note : REASONS[status][0];
    // Without a count to continue, the saved format still needs a serving side.
    const unknownServer = status === 'not_point' && !this.app.project.score_views[this.clip.name].incoming;
    $('reason-server-row').hidden = !unknownServer; $('reason-server').value = this.app.project.match.first_server;
    $('reason-form').hidden = false; $('reason-note').focus(); $('reason-note').select(); $('reason-form').scrollIntoView({block: 'nearest'});
  }
  closeReason() { $('reason-form').hidden = true; this.reason = null; }
  saveReason() {
    const note = $('reason-note').value.trim(), server = $('reason-server-row').hidden ? {} : {server: $('reason-server').value, server_source: 'manual'};
    if (!note) throw new Error('理由を入力してください。');
    return this.save({status: this.reason, note, ...server});
  }

  // ---- typed corrections
  toggleFix() { $('score-before').disabled = $('before-chain').checked; }
  async saveFix() {
    const {name, score} = this.clip, server = $('score-server').value;
    const changes = {status: score?.status ?? 'auto', winner: score?.winner ?? null, note: $('score-note').value,
      server: server === 'auto' ? null : server, server_source: server === 'auto' ? 'auto' : 'manual'};
    if ($('before-typed').checked) {
      const keys = this.app.project.match.rules.type === 'tennis' ? KEYS : KEYS.slice(1);
      changes.before = Object.fromEntries(keys.map(key => [key, SIDES.map(side => $(`score-${key}-${side.toLowerCase()}`).valueAsNumber)]));
    }
    const chain = $('before-chain').checked;
    if (await this.app.edit(project => {
      const clip = project.clips.find(item => item.name === name), value = scoreOf(project, clip, changes);
      return {action: 'set_score', name, score: chain && value.status !== 'not_point' ? {...value, before_source: 'chain', before: null} : value};
    })) { $('score-fix').open = false; notice(`${name} のカウントを直しました`, {key: 'score', action: {label: '取り消す', run: () => this.app.undo()}}); }
  }

  // ---- match settings and CSV
  toggleRules() {
    const tennis = $('match-type').value === 'tennis';
    $('match-soft').hidden = $('match-games').disabled = tennis; $('match-hard').hidden = !tennis;
  }
  async saveMatch() {
    const type = $('match-type').value, previous = this.app.project.match?.rules;
    const rules = type === 'soft_tennis' ? {type, match_games: $('match-games').valueAsNumber}
      : {type, best_of: Number($('match-best-of').value), no_ad: $('match-no-ad').checked, final_set: $('match-final-set').value};
    if (previous?.type === type && 'version' in previous) rules.version = previous.version;
    const match = {rules, sides: {A: $('match-a').value, B: $('match-b').value}, first_server: $('match-first-server').value};
    const first = !this.app.project.match;
    if (!await this.app.edit(() => ({action: 'set_match', match}))) return;
    $('match-settings').open = false; notice('試合の設定を保存しました');
    if (first) this.app.enterStep('score');
  }
  async download() {
    const {revision, match_id: match} = this.app.project;
    const url = URL.createObjectURL(await (await this.app.api.request(`score-csv?revision=${revision}`)).blob());
    h('a', {href: url, download: `${match}-scores.csv`}).click();
    setTimeout(() => URL.revokeObjectURL(url), 0);
  }
  async upload() {
    const input = $('score-csv-file'), text = new TextDecoder('utf-8', {fatal: true}).decode(await input.files[0].arrayBuffer());
    if (await this.app.edit(() => ({action: 'import_scores', csv_text: text}))) { input.value = ''; notice('CSV のカウントを取り込みました', {action: {label: '取り消す', run: () => this.app.undo()}}); }
  }

  // ---- drawing
  rowDetail(clip) {
    const view = this.app.project.score_views[clip.name], {score} = clip, item = h('span', {className: 'detail'});
    if (!score) { item.append(h('i', {}, '未入力')); return item; }
    if (view.before_points !== null) item.append(view.before_points, ' ');
    if (score.winner) item.append(h('b', {className: `side-${score.winner}`}, `${score.winner} の得点`));
    else item.append(h('i', {}, score.status === 'auto' ? 'まだ' : STATUS[score.status]));
    const warnings = [view.chain_broken && 'つながり切れ', view.discontinuous && 'カウントの飛び', view.expected_server && 'サーブ順の違い'].filter(Boolean);
    if (warnings.length) item.append(h('em', {}, ` ${warnings.join('・')}`));
    return item;
  }
  load(project) {
    const {match} = project, rules = match?.rules;
    $('match-summary').textContent = match
      ? `${this.side('A')} 対 ${this.side('B')} · ${rules.type === 'tennis' ? `硬式${rules.best_of}セット` : `ソフト${rules.match_games}ゲーム`}` : '';
    if (!match) $('match-settings').open = true;
    if ($('match-form').contains(document.activeElement)) return; // do not overwrite what is being typed
    $('match-a').value = match?.sides.A ?? 'A'; $('match-b').value = match?.sides.B ?? 'B';
    $('match-first-server').value = match?.first_server ?? 'A';
    $('match-type').value = rules?.type ?? 'soft_tennis'; $('match-games').value = rules?.match_games ?? 7;
    $('match-best-of').value = rules?.best_of ?? 3; $('match-no-ad').checked = rules?.no_ad ?? false;
    $('match-final-set').value = rules?.final_set ?? 'tie_break';
    this.toggleRules();
  }
  render() {
    const {project, prefs} = this.app, {clip} = this, {match} = project;
    const clips = ordered(project.clips), decided = clips.filter(item => item.score && item.score.status !== 'auto').length;
    $('score-guide').hidden = Boolean(match && clip);
    $('score-guide').textContent = !clips.length ? '先に「2 切り出し」でクリップを作ります。'
      : !match ? '試合の設定を保存すると、カウントの入力を始められます。' : '下の一覧からクリップを選びます。';
    $('score-work').hidden = !match || !clip;
    $('score-csv').hidden = !match; $('auto-next').checked = prefs.autoNext;
    $('score-progress').textContent = clips.length ? `${decided} / ${clips.length} 件` : '';
    if ($('score-work').hidden) return;
    if (this.drawn !== clip.name) { this.drawn = clip.name; this.closeReason(); $('score-fix').open = false; }
    const view = project.score_views[clip.name], {score} = clip, start = opening(project, clip);
    $('score-clip').textContent = placeIn(clips, clip.name);
    this.drawBoard(start, view);
    for (const side of SIDES) {
      const button = $(`winner-${side.toLowerCase()}`);
      button.querySelector('strong').textContent = this.side(side);
      button.classList.toggle('chosen', score?.winner === side); button.disabled = !start && !this.app.saving;
    }
    for (const button of document.querySelectorAll('[data-status]')) button.classList.toggle('chosen', score?.status === button.dataset.status);
    $('score-saved-note').textContent = score?.note ? `メモ: ${score.note}` : ''; $('score-saved-note').hidden = !score?.note;
    // While the clip before is still being saved, its result is simply not known yet.
    if (this.app.saving) $('score-warning').hidden = true; else this.drawWarning(clip, view, start);
    if (!$('score-form').contains(document.activeElement)) this.fillFix(score, start);
    $('score-clear').disabled = !score;
  }
  drawBoard(start, view) {
    const {match} = this.app.project, tennis = match.rules.type === 'tennis';
    const split = start?.points.match(/^(\d+)–(\d+)$/), row = side => {
      const at = SIDES.indexOf(side), cells = [h('td', {className: 'serve'}, start?.server === side ? '● サーブ' : ''), h('th', {scope: 'row', className: `side-${side}`}, this.side(side))];
      if (tennis) cells.push(h('td', {}, start ? String(start.count.sets?.[at] ?? 0) : '—'));
      cells.push(h('td', {}, start ? String(start.count.games[at]) : '—'));
      if (!start || split) cells.push(h('td', {className: 'points'}, split ? split[at + 1] : '—'));
      else if (side === 'A') cells.push(h('td', {className: 'points wide', rowSpan: 2}, start.points));
      return h('tr', {}, ...cells);
    };
    $('scoreboard').replaceChildren(h('tr', {}, ...['', '', ...(tennis ? ['セット'] : []), 'ゲーム', 'ポイント'].map(text => h('th', {scope: 'col'}, text))), row('A'), row('B'));
    $('score-after').textContent = view.after ? `この得点のあと: ${countText(view.after)}` : '';
  }
  drawWarning(clip, view, start) {
    const messages = [], unknown = start ? null : whyUnknown(this.app.project, clip);
    this.gap = unknown?.gap ?? null;
    const resumable = view.chain_broken && !this.gap && view.incoming;
    if (resumable) messages.push(`前のクリップとのつながりが切れています。前から数えると ${countText(view.incoming)} です。`);
    else if (unknown) messages.push(unknown.text);
    if (view.discontinuous) messages.push('手で入れた開始前のカウントが、前のクリップの終わりと違います。');
    if (view.expected_server) messages.push(`サーブ側が順番と合いません（順番では ${this.side(view.expected_server)}）。`);
    $('score-warning').hidden = !messages.length; $('score-warning-text').textContent = messages.join(' ');
    $('score-to-gap').hidden = !this.gap; $('score-continue').hidden = !resumable;
  }
  fillFix(score, start) {
    const tennis = this.app.project.match.rules.type === 'tennis', chain = Boolean(start && start.source === 'chain');
    $('before-chain').disabled = !chain && !this.app.project.score_views[this.clip.name].chain_available;
    $('before-chain').checked = chain; $('before-typed').checked = !chain; this.toggleFix();
    for (const element of document.querySelectorAll('.score-sets')) { element.hidden = !tennis; if ('disabled' in element) element.disabled = !tennis; }
    for (const key of KEYS) SIDES.forEach((side, at) => { $(`score-${key}-${side.toLowerCase()}`).value = start?.count[key]?.[at] ?? (start ? 0 : ''); });
    $('score-server').value = score?.server_source === 'manual' ? score.server : 'auto';
    for (const side of SIDES) $('score-server').querySelector(`[value=${side}]`).textContent = `${this.side(side)}（手で指定）`;
    $('score-note').value = score?.note ?? '';
    $('score-input-hint').textContent = tennis ? '0・15・30・40 は 0・1・2・3、アドバンテージは 4 対 3。タイブレークはそのままの点数。'
      : 'デュースは 3 対 3、アドバンテージは 4 対 3。ファイナルゲームはそのままの点数。';
  }
}

function countText(count) {
  const sets = count.sets ? `セット ${count.sets.join('–')}  ` : '';
  return `${sets}ゲーム ${count.games.join('–')}  ${count.points_label === FINISHED ? FINISHED : `ポイント ${count.points_label}`}`;
}
