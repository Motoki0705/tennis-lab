// node --test tests/unit/tennis_scene/point_outcome_review/point_outcome.test.mjs
import assert from 'node:assert/strict';
import {test} from 'node:test';
import * as M from '../../../../src/tennis_scene/point_outcome_review/point_outcome.mjs';

const FPS = 59.94005994005994;
const LABELS = {
  causes:{net_error:'ネットミス', out_long:'バックアウト', out_wide:'サイドアウト', out_both:'バック・サイドアウト',
    double_fault:'ダブルフォルト', unreturned:'返球なし', other:'その他', unknown:'判定できない'},
  unreturned_details:{serve_ace:'サービスエース', rally_untouched:'ラリーで触れず'},
  other_details:{failed_to_clear_no_net:'ネットに届かず自分の側に落ちた'},
  subtypes:{serve_overhead:['オーバーハンドサーブ', 'サーブ'], groundstroke_forehand:['フォアハンド', 'フォア'],
    volley_center:['ボレー', 'ボレー'], bounce:['バウンド', 'バウンド'], net_fault:['ネットにかかった', 'ネット']},
  serve_subtypes:['serve_overhead', 'serve_underhand'],
};
const TILES = {cam0:[0, 0, 1280, 720], cam1:[1280, 0, 1280, 720], cam2:[0, 720, 1280, 720], cam3:[1280, 720, 1280, 720]};

// clip_000 of the real match: B (on -1) hits into the net, A (on +1) wins.
function netRow() {
  return {
    name:'clip_000', fps:FPS, start:179, stop:356, num_frames:356, camera_ids:['cam0', 'cam1', 'cam2', 'cam3'],
    input_sha256:'a'.repeat(64),
    point:{
      clip_id:'match_001/clip_000', terminal_cause:'net_error', cause_detail:null, undetermined_reason:null,
      deciding_contact_event_id:'e006', deciding_contact_side:-1, winner_side:1, winner_team:'A',
      terminal_event_id:'e007', terminal_frame:326, terminal_time_s:326 / FPS, confidence:'high',
      rationale:'cam1で網が揺れる。', evidence:{cameras:['cam1', 'cam2'], frames:[318, 326]}, provenance:'ai_draft',
    },
    draft:{},
    contacts:[
      {id:'e001', kind:'shot', subtype:'serve_overhead', frame:132, side:-1, in_point:true},
      {id:'e003', kind:'shot', subtype:'groundstroke_forehand', frame:198, side:1, in_point:true},
      {id:'e004', kind:'shot', subtype:'volley_center', frame:225, side:-1, in_point:true},
      {id:'e005', kind:'bounce', subtype:'bounce', frame:274, side:null, in_point:true},
      {id:'e006', kind:'shot', subtype:'groundstroke_forehand', frame:299, side:-1, in_point:true},
      {id:'e007', kind:'net', subtype:'net_fault', frame:326, side:null, in_point:true},
    ],
    side_by_team:{A:1, B:-1},
    rationale:{observation:'cam1で網が揺れる。', score:{manual_team:'A', manual_side:1, visual_side:1}},
    main_camera:{camera:'cam1', cited:'cam1', issue:null},
    video:{width:2560, height:1440, tiles:structuredClone(TILES)},
    focus:{start:269, stop:356, basis:'decision_to_end'},
  };
}

function unknownRow() {
  const row = netRow();
  row.name = 'clip_002';
  row.input_sha256 = 'b'.repeat(64);
  Object.assign(row.point, {
    clip_id:'match_001/clip_002', terminal_cause:'unknown', undetermined_reason:'Occluded',
    deciding_contact_event_id:null, deciding_contact_side:null, terminal_event_id:null, terminal_frame:null,
    terminal_time_s:null, confidence:'low', winner_side:null, winner_team:null,
  });
  row.side_by_team = null;
  row.focus = {start:179, stop:356, basis:'clip'};
  return row;
}

const payload = () => ({
  latest_review_date:'2026-12-05', causes:Object.keys(LABELS.causes), unreturned_details:['serve_ace', 'rally_untouched'],
  labels:structuredClone(LABELS), rows:[netRow(), unknownRow()],
});

class MemoryStorage {
  constructor(entries = {}) { this.map = new Map(Object.entries(entries)); }
  getItem(key) { return this.map.has(key) ? this.map.get(key) : null; }
  setItem(key, value) { this.map.set(key, String(value)); }
  removeItem(key) { this.map.delete(key); }
}

test('a well formed payload passes and every malformed part is named', () => {
  assert.equal(M.checkPayload(payload()).rows.length, 2);
  const broken = [
    [data => { delete data.labels.causes.other; }, /終了原因 other の表示名/],
    [data => { data.rows[0].contacts[1].kind = 'lob'; }, /clip_000: 出来事 e003/],
    [data => { data.rows[0].point.deciding_contact_side = 2; }, /打った側が不正/],
    [data => { data.rows[0].side_by_team = {A:1, B:1}; }, /ペアとコートの対応/],
    [data => { data.rows[0].video.tiles.cam3 = [1280, 720, 1281, 720]; }, /枠の外/],
    [data => { delete data.rows[0].video.tiles.cam2; }, /映像の配置/],
    [data => { data.rows[0].focus.stop = 357; }, /繰り返す範囲/],
    [data => { data.rows[1].name = 'clip_000'; }, /同じクリップ/],
    [data => { data.rows[0].main_camera.camera = 'cam9'; }, /表示するカメラ/],
  ];
  for (const [damage, message] of broken) {
    const data = payload();
    damage(data);
    assert.throws(() => M.checkPayload(data), error => error instanceof M.PayloadError && message.test(error.message));
  }
});

test('the card names pairs, not court sides', () => {
  const data = payload();
  const said = M.describePoint(data, data.rows[0], data.rows[0].point);
  assert.deepEqual(said, {
    cause:'ネットミス', reason:null, hitter:'Bペアの打球', winner:'Aペアの得点',
    decision:'フォアハンド · 4.99秒', end:'ネットにかかった · 5.44秒', confidence:'高',
  });
  assert.equal(M.hitterName(data.rows[1], 'e006', -1), '打った側のペアが不明（ペアとコートの対応が分からない）');
  assert.equal(M.hitterName(data.rows[0], 'e006', null), '打ったペアが不明');
  assert.deepEqual(M.scoreCheck(data.rows[0]), {manual:'得点の記録: Aペア', visual:'映像で見た得点側: Aペア', agrees:true});
  assert.equal(M.causeName(data, 'other', 'failed_to_clear_no_net'), 'その他（ネットに届かず自分の側に落ちた）');
  assert.equal(M.causeName(data, 'other', 'body_hit'), 'その他（コード body_hit）');
});

test('an untouched form is not a correction', () => {
  for (const row of payload().rows) {
    const form = M.initialForm(row);
    assert.equal(M.isDirty(row, form), false);
    assert.equal(M.isDirty(row, {...form, phrases:['映像で確認した']}), true);
    assert.equal(M.isDirty(row, {...form, confidence:'medium'}), true);
  }
  const row = netRow();
  // A side under "no deciding shot" is not part of the label.
  assert.equal(M.isDirty(unknownRow(), {...M.initialForm(unknownRow()), side:1}), false);
  assert.equal(M.isDirty(row, {...M.initialForm(row), side:1}), true);
});

test('corrections send only changed fields, computed as the previous page did', () => {
  const row = netRow();
  const base = M.initialForm(row);
  // Out long by the same hitter, ending on the bounce: the cause and the terminal event change.
  assert.deepEqual(M.correctionChanges(row, {...base, cause:'out_long', terminal:'e005', phrases:['ベースラインの外に落ちた']}), {
    terminal_cause:'out_long', terminal_event_id:'e005', terminal_frame:274, terminal_time_s:274 / FPS,
    rationale:'ベースラインの外に落ちた。',
  });
  // A different deciding shot carries the side the form holds; no shot clears it.
  assert.deepEqual(M.correctionChanges(row, {...base, contact:'e004', side:-1, note:'ボレーが決め手'}), {
    deciding_contact_event_id:'e004', rationale:'ボレーが決め手',
  });
  assert.deepEqual(M.correctionChanges(row, {...base, contact:'e003', side:1, note:'x'}), {
    deciding_contact_event_id:'e003', deciding_contact_side:1, rationale:'x',
  });
  assert.deepEqual(M.correctionChanges(row, {...base, contact:null, terminal:null, note:'見えない'}), {
    terminal_event_id:null, terminal_frame:null, terminal_time_s:null, deciding_contact_event_id:null,
    deciding_contact_side:null, rationale:'見えない',
  });
  // An event id outside the list keeps the stored frame and time.
  assert.deepEqual(M.correctionChanges(row, {...base, terminal:'e099', note:'y'}), {terminal_event_id:'e099', rationale:'y'});
  // Unknown takes the trimmed reason; unreturned and other take the detail.
  assert.deepEqual(M.correctionChanges(row, {...base, cause:'unknown', reason:'  隠れて見えない ', confidence:'low', note:'z'}), {
    terminal_cause:'unknown', undetermined_reason:'隠れて見えない', confidence:'low', rationale:'z',
  });
  assert.deepEqual(M.correctionChanges(row, {...base, cause:'unreturned', unreturned:'rally_untouched', note:'z'}), {
    terminal_cause:'unreturned', cause_detail:'rally_untouched', rationale:'z',
  });
  const unknown = unknownRow();
  assert.deepEqual(M.correctionChanges(unknown, {...M.initialForm(unknown), cause:'other', other:'body_hit', note:'体に当たった'}), {
    terminal_cause:'other', cause_detail:'body_hit', undetermined_reason:null, rationale:'体に当たった',
  });
  assert.deepEqual(Object.keys(M.correctionEntry(row, {...base, cause:'out_long', terminal:'e005', note:'n'})),
    ['clip_name', 'input_sha256', 'provenance', 'changes', 'reviewed', 'note']);
  assert.equal(M.correctionEntry(row, {...base, note:'n'}).note, 'n');
  assert.deepEqual(M.confirmationEntry(row), {
    clip_name:'clip_000', input_sha256:'a'.repeat(64), provenance:'human_reviewed', changes:{}, reviewed:null, note:null,
  });
});

test('every rule of a correction has its own Japanese reason', () => {
  const data = payload();
  const row = data.rows[0];
  const base = {...M.initialForm(row), phrases:['理由']};
  const problem = form => M.correctionProblem(data, row, form);
  assert.equal(problem(base), null);
  assert.match(problem({...base, phrases:[]}), /根拠/);
  assert.match(problem({...base, cause:'double_fault'}), /ダブルフォルト/);
  assert.match(problem({...base, cause:'unreturned'}), /返球なしの種類/);
  assert.match(problem({...base, cause:'other', other:'Body'}), /英小文字/);
  assert.equal(problem({...base, cause:'other', other:'body_hit'}), null);
  assert.match(problem({...base, cause:'unknown', reason:'  '}), /判定できない理由/);
  assert.match(problem({...base, contact:'e006', terminal:'e005'}), /決め手の打球より後/);
  const outside = {...row, contacts:row.contacts.map(item => (item.id === 'e004' ? {...item, in_point:false} : item))};
  assert.match(M.correctionProblem(data, outside, {...base, contact:'e004'}), /ポイントの外/);
  const double = {...row, point:{...row.point, terminal_cause:'double_fault'}};
  const doubleBase = {...M.initialForm(double), phrases:['理由']};
  assert.match(M.correctionProblem(data, double, {...doubleBase, cause:'net_error'}), /サーブ試行/);
  assert.match(M.correctionProblem(data, double, {...doubleBase, contact:'e003'}), /サーブを選んで/);
  const conflict = {...row, point:{...row.point, review_conflict:{status:'pending_human_review'}}};
  assert.match(M.correctionProblem(data, conflict, base), /カウントと照合/);
});

test('rationale phrases and the free note make one sentence list', () => {
  const form = {phrases:['ボールがネットにかかった', 'cam1の映像で確認した'], note:''};
  assert.equal(M.rationaleOf(form), 'ボールがネットにかかった。cam1の映像で確認した。');
  assert.equal(M.rationaleOf({...form, note:' 打点は手前 '}), 'ボールがネットにかかった。cam1の映像で確認した。打点は手前');
  assert.equal(M.rationaleOf({phrases:[], note:' 体に当たった '}), '体に当たった');
  assert.equal(M.rationaleOf({phrases:[], note:'  '}), '');
  const data = payload();
  const row = data.rows[0];
  const choices = M.phraseChoices(data, row, {...M.initialForm(row), cause:'out_long', contact:'e004', side:-1}, 'cam2');
  assert.deepEqual(choices, ['ベースラインの外に落ちた', '決め手の打球が違う', 'cam2の映像で確認した']);
});

test('drafts restore only for the same clip input and disappear otherwise', () => {
  const data = payload();
  const [net, unknown] = data.rows;
  const storage = new MemoryStorage();
  M.storeDecision(storage, net, {kind:'confirmed'});
  const correction = {...M.initialForm(unknown), cause:'other', other:'body_hit', note:'体に当たった'};
  M.storeDecision(storage, unknown, {kind:'corrected', form:correction});
  storage.setItem(M.STORAGE_PREFIX + 'match_001/clip_999', 'kept');
  const restored = M.restoreDecisions(storage, data);
  assert.deepEqual([...restored.decisions], [['clip_000', {kind:'confirmed'}], ['clip_002', {kind:'corrected', form:correction}]]);
  assert.deepEqual([restored.stale, restored.broken], [[], []]);

  const changed = payload();
  changed.rows[0].input_sha256 = 'c'.repeat(64);
  const again = M.restoreDecisions(storage, changed);
  assert.deepEqual([...again.decisions.keys()], ['clip_002']);
  assert.deepEqual(again.stale, ['clip_000']);
  assert.equal(storage.getItem(M.draftKey(net)), null);

  storage.setItem(M.draftKey(net), '{not json');
  const invalid = {...correction, other:'Body Hit'};
  M.storeDecision(storage, unknown, {kind:'corrected', form:invalid});
  const third = M.restoreDecisions(storage, data);
  assert.equal(third.decisions.size, 0);
  assert.deepEqual(third.broken, ['clip_000', 'clip_002']);
  M.storeDecision(storage, net, {kind:'confirmed'});
  M.clearDecisions(storage, data);
  assert.deepEqual([...storage.map.keys()], [M.STORAGE_PREFIX + 'match_001/clip_999']);
});

test('the posted round has every clip in order and respects the saved date', () => {
  const data = payload();
  const decisions = new Map([['clip_002', {kind:'confirmed'}]]);
  assert.deepEqual(M.reviewRound(data, decisions, new Date(2026, 11, 20)), {
    problem:'まだ判定していないクリップがあります（1件）。', clips:['clip_000'],
  });
  decisions.set('clip_000', {kind:'corrected', form:{...M.initialForm(data.rows[0]), confidence:'medium', note:'n'}});
  assert.match(M.reviewRound(data, decisions, new Date(2026, 11, 4, 12)).problem, /日付/);
  const {round} = M.reviewRound(data, decisions, new Date(2026, 11, 20, 9));
  assert.equal(round.date, '2026-12-20');
  assert.deepEqual(round.reviewer, {kind:'human', role:'human'});
  assert.deepEqual(round.points.map(point => [point.clip_name, point.provenance, point.changes]), [
    ['clip_000', 'human_corrected', {confidence:'medium', rationale:'n'}],
    ['clip_002', 'human_reviewed', {}],
  ]);
});

test('server errors become Japanese and name the clips to open', () => {
  const data = payload();
  const check = (detail, message, clips) => {
    const explained = M.explainSaveError(detail, data);
    assert.match(explained.message, message);
    assert.deepEqual(explained.clips, clips);
    assert.equal(explained.detail, detail);
  };
  check('Review all shown clips. Missing: clip_002', /未判定: clip_002/, ['clip_002']);
  check('Invalid match point match_001/clip_000: Terminal frame/time disagrees with the annotation timeline', /終わりの時点が注釈と合いません/, ['clip_000']);
  check('Invalid match point match_001/clip_002: Unknown or incompatible annotated event ID: e9', /注釈にない出来事/, ['clip_002']);
  check('clip_000: changing a double fault requires reviewing the serve attempts', /サーブ試行/, ['clip_000']);
  check('Point review refers to different input: match_001/clip_000', /元データが変わりました/, ['clip_000']);
  check('The review inputs changed. Restart the review command', /起動し直して/, []);
  check('Invalid match point match_001/clip_000: Something new', /検査を通りませんでした（Something new）/, ['clip_000']);
  check('1 validation error for ReviewRound', /形が、サーバの想定と違います/, []);
  check('clip_0000 is not here', /受け付けませんでした/, []);
});

test('frames map to the middle of their display interval', () => {
  const row = netRow();
  assert.equal(M.videoFrames(row), 177);
  // A presented frame reports its start time; a seek aims at the middle of the frame.
  assert.equal(M.videoFrameAt(row, 40 / FPS), 40);
  assert.equal(M.videoFrameAt(row, Math.round(40 / FPS * 1e6) / 1e6), 40);
  assert.ok(M.seekTime(row, 40) > 40 / FPS && M.seekTime(row, 40) < 41 / FPS);
  assert.equal(M.videoFrameAt(row, 999), 176);
  assert.equal(M.adjacentContact(row, 299, 1).id, 'e007');
  assert.equal(M.adjacentContact(row, 299, -1).id, 'e005');
  assert.equal(M.adjacentContact(row, 198, -1), null, 'contacts before the video window are not targets');
  assert.equal(M.adjacentContact(row, 326, 1), null);
});
