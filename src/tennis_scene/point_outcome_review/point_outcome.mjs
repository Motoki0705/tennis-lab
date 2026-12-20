// Decisions, saved drafts and wording for the point outcome review page.
// Nothing here touches the DOM, so `node --test` can check it directly.

export const STORAGE_PREFIX = 'tennis-lab/point-outcome-review/v1/';
export const CONFIDENCES = Object.freeze({high:'高', medium:'中', low:'低'});
export const CONTACT_KINDS = Object.freeze(['shot', 'bounce', 'net', 'unknown']);
// How the loop the page opens with is bounded: a short button label and its explanation.
export const FOCUS_BASES = Object.freeze({
  decision_to_end:{label:'決め手〜終わり', title:'決め手の打球の0.5秒前から終わりの1秒後まで'},
  decision:{label:'決め手の前後', title:'決め手の打球の0.5秒前から1秒後まで'},
  end:{label:'終わりの前後', title:'終わりの0.5秒前から1秒後まで'},
  clip:{label:'映像全体', title:'映像全体'},
});
const OTHER_CODE = /^[a-z][a-z0-9_]*$/;
// The order of the fields matches the change set the server has always received.
const CHANGE_ORDER = Object.freeze([
  'terminal_cause', 'cause_detail', 'undetermined_reason', 'terminal_event_id', 'terminal_frame',
  'terminal_time_s', 'deciding_contact_event_id', 'deciding_contact_side', 'confidence', 'rationale',
]);
export const REASON_PHRASES = Object.freeze([
  'ボールが隠れて見えない', '映像が途中で切れている', '着地点が見えない', 'ネットに触れたか見えない',
]);
const CAUSE_PHRASES = Object.freeze({
  net_error:['ボールがネットにかかった'],
  out_long:['ベースラインの外に落ちた'],
  out_wide:['サイドラインの外に落ちた'],
  out_both:['ベースラインとサイドラインの外に落ちた'],
  double_fault:['2本目のサーブもフォルトだった'],
  unreturned:[],
  other:[],
  unknown:['映像では終わり方を判定できない'],
});
const DETAIL_PHRASES = Object.freeze({
  serve_ace:'サーブに相手が触れなかった',
  rally_untouched:'相手が触れずにボールが抜けた',
  failed_to_clear_no_net:'ネットに届かず打った側のコートに落ちた',
});

export class PayloadError extends Error {
  constructor(message) { super(message); this.name = 'PayloadError'; }
}

const isSide = value => value === -1 || value === 1;
const isFrame = (value, row) => Number.isInteger(value) && value >= 0 && value < row.num_frames;
function require(condition, message) {
  if (!condition) throw new PayloadError(message);
}

/** Reject a payload the page was not written for, instead of guessing around it. */
export function checkPayload(data) {
  require(data !== null && typeof data === 'object', 'データがありません。');
  for (const key of ['latest_review_date', 'causes', 'unreturned_details', 'labels', 'rows']) {
    require(key in data, `データに ${key} がありません。`);
  }
  const labels = data.labels;
  require(Array.isArray(data.causes) && data.causes.length > 0, '終了原因の一覧がありません。');
  require(labels && typeof labels === 'object', '表示名がありません。');
  for (const cause of data.causes) require(typeof labels.causes?.[cause] === 'string', `終了原因 ${cause} の表示名がありません。`);
  require(Array.isArray(data.unreturned_details), '返球なしの種類がありません。');
  for (const detail of data.unreturned_details) {
    require(typeof labels.unreturned_details?.[detail] === 'string', `返球なしの種類 ${detail} の表示名がありません。`);
  }
  require(labels.other_details && typeof labels.other_details === 'object', 'その他の種類がありません。');
  for (const code of Object.keys(labels.other_details)) require(OTHER_CODE.test(code), `その他の種類 ${code} が不正です。`);
  require(Array.isArray(labels.serve_subtypes) && labels.serve_subtypes.length > 0, 'サーブの種類がありません。');
  require(data.latest_review_date === null || /^\d{4}-\d{2}-\d{2}$/.test(data.latest_review_date), '保存済みレビューの日付が不正です。');
  require(Array.isArray(data.rows) && data.rows.length > 0, 'レビューするクリップがありません。');
  require(new Set(data.rows.map(row => row?.name)).size === data.rows.length, '同じクリップが2回含まれています。');
  for (const row of data.rows) checkRow(data, row);
  return data;
}

function checkRow(data, row) {
  const where = `クリップ ${row?.name ?? '(名前なし)'}`;
  const need = (condition, what) => require(condition, `${where}: ${what}`);
  need(typeof row.name === 'string' && row.name.length > 0, '名前がありません。');
  need(Number.isFinite(row.fps) && row.fps > 0, 'フレームレートが不正です。');
  need(Number.isInteger(row.num_frames) && row.num_frames > 0, 'フレーム数が不正です。');
  need(Number.isInteger(row.start) && Number.isInteger(row.stop) && row.start >= 0
    && row.start < row.stop && row.stop <= row.num_frames, '映像の範囲が不正です。');
  need(Array.isArray(row.camera_ids) && row.camera_ids.length > 0
    && new Set(row.camera_ids).size === row.camera_ids.length, 'カメラの一覧が不正です。');
  need(typeof row.input_sha256 === 'string' && /^[0-9a-f]{64}$/.test(row.input_sha256), '入力ハッシュが不正です。');
  const point = row.point;
  need(point && typeof point === 'object', '判定がありません。');
  need(typeof point.clip_id === 'string' && point.clip_id.endsWith(`/${row.name}`), 'クリップIDが不正です。');
  need(data.causes.includes(point.terminal_cause), `終了原因 ${point.terminal_cause} を扱えません。`);
  need(point.confidence in CONFIDENCES, '確信度が不正です。');
  need(point.deciding_contact_side === null || isSide(point.deciding_contact_side), '打った側が不正です。');
  need(point.winner_side === null || isSide(point.winner_side), '得点側が不正です。');
  need([null, 'A', 'B'].includes(point.winner_team), '得点したペアが不正です。');
  for (const key of ['cause_detail', 'undetermined_reason', 'deciding_contact_event_id', 'terminal_event_id']) {
    need(point[key] === null || typeof point[key] === 'string', `${key} が不正です。`);
  }
  need(point.terminal_frame === null || isFrame(point.terminal_frame, row), '終わりのフレームが不正です。');
  need(point.terminal_time_s === null || Number.isFinite(point.terminal_time_s), '終わりの時刻が不正です。');
  need(typeof point.rationale === 'string', 'AIの根拠がありません。');
  need(point.evidence && Array.isArray(point.evidence.cameras) && Array.isArray(point.evidence.frames), '根拠のカメラがありません。');
  need(Array.isArray(row.contacts), '出来事の一覧がありません。');
  need(new Set(row.contacts.map(contact => contact?.id)).size === row.contacts.length, '出来事のIDが重複しています。');
  for (const contact of row.contacts) {
    need(typeof contact.id === 'string' && CONTACT_KINDS.includes(contact.kind)
      && Array.isArray(data.labels.subtypes?.[contact.subtype]) && isFrame(contact.frame, row)
      && (contact.side === null || isSide(contact.side)) && typeof contact.in_point === 'boolean',
    `出来事 ${contact.id} の形が想定と違います。`);
  }
  const pairs = row.side_by_team;
  need(pairs === null || (isSide(pairs.A) && pairs.B === -pairs.A && Object.keys(pairs).length === 2), 'ペアとコートの対応が不正です。');
  need(row.rationale && typeof row.rationale.observation === 'string', 'AIの根拠の文がありません。');
  const score = row.rationale.score;
  need(score === null || (['A', 'B'].includes(score.manual_team) && isSide(score.manual_side)
    && (score.visual_side === null || isSide(score.visual_side))), 'AIの得点照合が不正です。');
  const main = row.main_camera;
  need(main && row.camera_ids.includes(main.camera)
    && [null, 'no_evidence_camera', 'evidence_camera_missing'].includes(main.issue), '表示するカメラが不正です。');
  const video = row.video;
  need(video && Number.isInteger(video.width) && Number.isInteger(video.height) && video.tiles
    && Object.keys(video.tiles).sort().join() === [...row.camera_ids].sort().join(), '映像の配置が不正です。');
  for (const [x, y, w, h] of Object.values(video.tiles)) {
    need([x, y, w, h].every(Number.isInteger) && x >= 0 && y >= 0 && w > 0 && h > 0
      && x + w <= video.width && y + h <= video.height, '映像の配置が枠の外にあります。');
  }
  const focus = row.focus;
  need(focus && focus.basis in FOCUS_BASES && Number.isInteger(focus.start) && Number.isInteger(focus.stop)
    && row.start <= focus.start && focus.start < focus.stop && focus.stop <= row.stop, '最初に繰り返す範囲が不正です。');
}

// ---------- wording ----------

export const pairName = team => `${team}ペア`;
export const seconds = (row, frame) => `${(frame / row.fps).toFixed(2)}秒`;

export function teamOfSide(row, side) {
  if (side === null || row.side_by_team === null) return null;
  return Object.keys(row.side_by_team).find(team => row.side_by_team[team] === side);
}

export function subtypeName(data, subtype, short = false) {
  return data.labels.subtypes[subtype][short ? 1 : 0];
}

export function causeName(data, cause, detail = null) {
  const name = data.labels.causes[cause];
  if (cause === 'unreturned' && detail !== null) {
    return `${name}（${data.labels.unreturned_details[detail] ?? '種類が不正'}）`;
  }
  if (cause === 'other' && detail !== null) {
    return `${name}（${data.labels.other_details[detail] ?? `コード ${detail}`}）`;
  }
  return name;
}

/** Who hit the deciding shot, in pair words. */
export function hitterName(row, contactId, side) {
  if (contactId === null) return '決め手の打球なし';
  if (side === null) return '打ったペアが不明';
  if (row.side_by_team === null) return '打った側のペアが不明（ペアとコートの対応が分からない）';
  return `${pairName(teamOfSide(row, side))}の打球`;
}

export function contactName(data, row, contact, {short = false, side = true} = {}) {
  const pieces = [subtypeName(data, contact.subtype, short), seconds(row, contact.frame)];
  if (side && contact.kind === 'shot') {
    const team = teamOfSide(row, contact.side);
    pieces.push(contact.side === null ? '打った側不明' : team ? pairName(team) : 'ペア不明');
  }
  return pieces.join(' · ');
}

/** The judgement a point row states, as the sentences the main card shows. */
export function describePoint(data, row, point) {
  const contacts = new Map(row.contacts.map(contact => [contact.id, contact]));
  const detail = point.terminal_cause === 'unknown' ? null : point.cause_detail;
  const decision = contacts.get(point.deciding_contact_event_id);
  const terminal = contacts.get(point.terminal_event_id);
  let end;
  if (terminal) end = `${subtypeName(data, terminal.subtype)} · ${seconds(row, terminal.frame)}`;
  else if (point.terminal_frame !== null) end = `${seconds(row, point.terminal_frame)}（出来事の指定なし）`;
  else end = '終わりの時点なし（映像の外）';
  return {
    cause:causeName(data, point.terminal_cause, detail),
    reason:point.terminal_cause === 'unknown' ? point.undetermined_reason : null,
    hitter:hitterName(row, point.deciding_contact_event_id, point.deciding_contact_side),
    winner:point.winner_team === null ? '得点したペアが不明' : `${pairName(point.winner_team)}の得点`,
    decision:decision ? subtypeName(data, decision.subtype) + ' · ' + seconds(row, decision.frame)
      : point.deciding_contact_event_id === null ? 'なし' : '注釈にない打球',
    end,
    confidence:CONFIDENCES[point.confidence],
  };
}

/** The appended score check of the AI explanation, in pair words. */
export function scoreCheck(row) {
  const score = row.rationale.score;
  if (score === null) return null;
  const visual = score.visual_side === null ? null : teamOfSide(row, score.visual_side);
  return {
    manual:`得点の記録: ${pairName(score.manual_team)}`,
    visual:score.visual_side === null ? null
      : visual ? `映像で見た得点側: ${pairName(visual)}` : '映像で見た得点側: ペア不明',
    agrees:score.visual_side === null ? null : score.visual_side === score.manual_side,
  };
}

// ---------- decisions ----------

export function initialForm(row) {
  const point = row.point;
  return {
    cause:point.terminal_cause,
    unreturned:point.terminal_cause === 'unreturned' ? point.cause_detail : null,
    other:point.terminal_cause === 'other' ? point.cause_detail : null,
    reason:point.terminal_cause === 'unknown' ? point.undetermined_reason : null,
    contact:point.deciding_contact_event_id,
    side:point.deciding_contact_side,
    terminal:point.terminal_event_id,
    confidence:point.confidence,
    phrases:[],
    note:'',
  };
}

export function formDetail(form) {
  const detail = {unreturned:form.unreturned, other:form.other, unknown:form.reason}[form.cause] ?? null;
  return detail === null ? null : detail.trim();
}

/** Quick-pick phrases become sentences; the free note follows exactly as typed. */
export function rationaleOf(form) {
  return form.phrases.map(phrase => `${phrase}。`).join('') + form.note.trim();
}

/** Whether the form says anything other than the current judgement. */
export function isDirty(row, form) {
  const initial = initialForm(row);
  return form.cause !== initial.cause
    || formDetail(form) !== formDetail(initial)
    || form.contact !== initial.contact
    || (form.contact !== null && form.side !== initial.side)
    || form.terminal !== initial.terminal
    || form.confidence !== initial.confidence
    || rationaleOf(form) !== '';
}

/** The first rule the correction breaks, in Japanese, or null. */
export function correctionProblem(data, row, form) {
  const initial = row.point;
  const cause = form.cause;
  const detail = formDetail(form) ?? '';
  const contact = row.contacts.find(item => item.id === form.contact);
  const terminal = row.contacts.find(item => item.id === form.terminal);
  if (initial.review_conflict) return '得点側に関わる食い違いは、試合のカウントと照合してください。';
  if (cause !== initial.terminal_cause && (cause === 'double_fault' || initial.terminal_cause === 'double_fault')) {
    return 'ダブルフォルトにする訂正と、ダブルフォルトをやめる訂正には、サーブ試行の確認が必要です。このページでは扱えません。';
  }
  if (!rationaleOf(form)) return '訂正の根拠を選ぶか、書いてください。';
  if (cause === 'unreturned' && !data.unreturned_details.includes(detail)) {
    return '返球なしの種類（サービスエース・ラリーで触れず）を選んでください。';
  }
  if (cause === 'other' && !OTHER_CODE.test(detail)) {
    return 'その他の種類を選ぶか、英小文字で始まるコード（英小文字・数字・_）を書いてください。';
  }
  if (cause === 'unknown' && !detail) return '判定できない理由を選ぶか、書いてください。';
  if (cause === 'double_fault' && contact && !data.labels.serve_subtypes.includes(contact.subtype)) {
    return 'ダブルフォルトの決め手の打球にはサーブを選んでください。';
  }
  if (contact && terminal && contact.frame > terminal.frame) return '終わった出来事は、決め手の打球より後のものを選んでください。';
  if (contact && !contact.in_point) return 'この打球はポイントの外なので、決め手の打球にできません。';
  return null;
}

/** Only the fields that differ from the current judgement, as the server expects. */
export function correctionChanges(row, form) {
  const initial = row.point;
  const cause = form.cause;
  const detail = formDetail(form) ?? '';
  const terminalId = form.terminal || null;
  const contactId = form.contact || null;
  const terminal = row.contacts.find(item => item.id === terminalId);
  const changed = {
    terminal_cause:cause,
    cause_detail:['unreturned', 'other'].includes(cause) ? detail : null,
    undetermined_reason:cause === 'unknown' ? detail : null,
    terminal_event_id:terminalId,
    terminal_frame:terminal ? terminal.frame : terminalId ? initial.terminal_frame : null,
    terminal_time_s:terminal ? terminal.frame / row.fps : terminalId ? initial.terminal_time_s : null,
    deciding_contact_event_id:contactId,
    deciding_contact_side:contactId ? form.side : null,
    confidence:form.confidence,
    rationale:rationaleOf(form).trim(),
  };
  return Object.fromEntries(CHANGE_ORDER.map(key => [key, changed[key]]).filter(([key, value]) => value !== initial[key]));
}

export function confirmationEntry(row) {
  return {clip_name:row.name, input_sha256:row.input_sha256, provenance:'human_reviewed', changes:{}, reviewed:null, note:null};
}

export function correctionEntry(row, form) {
  return {
    clip_name:row.name, input_sha256:row.input_sha256, provenance:'human_corrected',
    changes:correctionChanges(row, form), reviewed:null, note:rationaleOf(form).trim() || null,
  };
}

export function entryOf(row, decision) {
  if (decision.kind === 'confirmed') return confirmationEntry(row);
  if (decision.kind === 'corrected') return correctionEntry(row, decision.form);
  throw new Error(`Unknown decision kind: ${decision.kind}`);
}

/** The point as it reads after the decision, for the summary of a correction. */
export function decidedPoint(row, decision) {
  return {...row.point, ...entryOf(row, decision).changes};
}

export function localDate(now) {
  return new Date(now.getTime() - now.getTimezoneOffset() * 60_000).toISOString().slice(0, 10);
}

/** The one round the page posts, or the reason it cannot be posted yet. */
export function reviewRound(data, decisions, now) {
  const missing = data.rows.filter(row => !decisions.has(row.name));
  if (missing.length) return {problem:`まだ判定していないクリップがあります（${missing.length}件）。`, clips:missing.map(row => row.name)};
  const date = localDate(now);
  if (data.latest_review_date && date < data.latest_review_date) {
    return {problem:'この端末の日付が、保存済みのレビューの日付より前です。端末の日付を確認してください。', clips:[]};
  }
  return {round:{date, reviewer:{kind:'human', role:'human'}, points:data.rows.map(row => entryOf(row, decisions.get(row.name)))}};
}

// ---------- drafts kept in the browser ----------

export const draftKey = row => STORAGE_PREFIX + row.point.clip_id;

function cleanForm(raw) {
  const text = value => (value === null || typeof value === 'string' ? value : undefined);
  const form = {
    cause:raw?.cause, unreturned:text(raw?.unreturned), other:text(raw?.other), reason:text(raw?.reason),
    contact:text(raw?.contact), side:raw?.side, terminal:text(raw?.terminal), confidence:raw?.confidence,
    phrases:raw?.phrases, note:raw?.note,
  };
  const valid = typeof form.cause === 'string' && Object.values(form).every(value => value !== undefined)
    && (form.side === null || isSide(form.side)) && form.confidence in CONFIDENCES
    && Array.isArray(form.phrases) && form.phrases.every(item => typeof item === 'string')
    && typeof form.note === 'string';
  return valid ? form : null;
}

export function storeDecision(storage, row, decision) {
  storage.setItem(draftKey(row), JSON.stringify({input_sha256:row.input_sha256, decision}));
}

export function forgetDecision(storage, row) {
  storage.removeItem(draftKey(row));
}

/** Restore decisions whose clip input is unchanged, and delete every other draft. */
export function restoreDecisions(storage, data) {
  const decisions = new Map();
  const stale = [];
  const broken = [];
  for (const row of data.rows) {
    const raw = storage.getItem(draftKey(row));
    if (raw === null) continue;
    let saved;
    try {
      saved = JSON.parse(raw);
    } catch {
      saved = null;
    }
    if (saved?.input_sha256 !== row.input_sha256) {
      storage.removeItem(draftKey(row));
      (saved === null ? broken : stale).push(row.name);
      continue;
    }
    const decision = saved.decision;
    if (decision?.kind === 'confirmed' && !row.point.review_conflict) {
      decisions.set(row.name, {kind:'confirmed'});
      continue;
    }
    const form = decision?.kind === 'corrected' ? cleanForm(decision.form) : null;
    if (form !== null && data.causes.includes(form.cause) && isDirty(row, form) && correctionProblem(data, row, form) === null) {
      decisions.set(row.name, {kind:'corrected', form});
      continue;
    }
    storage.removeItem(draftKey(row));
    broken.push(row.name);
  }
  return {decisions, stale, broken};
}

export function clearDecisions(storage, data) {
  for (const row of data.rows) storage.removeItem(draftKey(row));
}

// ---------- quick phrases ----------

export function phraseChoices(data, row, form, camera) {
  const initial = initialForm(row);
  const detail = formDetail(form);
  const choices = [...(CAUSE_PHRASES[form.cause] ?? [])];
  if (detail !== null && DETAIL_PHRASES[detail]) choices.push(DETAIL_PHRASES[detail]);
  if (form.contact !== initial.contact) choices.push('決め手の打球が違う');
  if (form.contact !== null && form.side !== initial.side) choices.push('打ったペアが違う');
  if (form.terminal !== initial.terminal) choices.push('終わった出来事が違う');
  choices.push(`${camera}の映像で確認した`);
  return [...new Set([...choices, ...form.phrases])];
}

// ---------- timeline ----------

export const videoFrames = row => row.stop - row.start;
/** Seek to the middle of a frame so rounding cannot show its neighbour. */
export const seekTime = (row, videoFrame) => (videoFrame + 0.5) / row.fps;
export function videoFrameAt(row, mediaTime) {
  return Math.min(videoFrames(row) - 1, Math.max(0, Math.round(mediaTime * row.fps)));
}
export const inVideo = (row, frame) => row.start <= frame && frame < row.stop;
export const position = (row, frame) => (frame - row.start + 0.5) / videoFrames(row);

/** The nearest contact before or after the shown source frame. */
export function adjacentContact(row, sourceFrame, direction) {
  const visible = row.contacts.filter(contact => inVideo(row, contact.frame)).sort((a, b) => a.frame - b.frame);
  return direction < 0
    ? visible.filter(contact => contact.frame < sourceFrame).at(-1) ?? null
    : visible.find(contact => contact.frame > sourceFrame) ?? null;
}

// ---------- save errors ----------

const INNER_ERRORS = [
  [/^Invalid terminal cause$/, () => '終了原因が不正です。'],
  [/^Unreturned points require the serve or rally detail$/, () => '返球なしには、サービスエースかラリーで触れずを指定してください。'],
  [/^Other causes require a protocol detail code$|^cause_detail requires nonempty text$/, () => 'その他には、英小文字のコードを指定してください。'],
  [/^Cause detail is reserved for unreturned and other$/, () => '種類は、返球なしとその他にだけ指定できます。'],
  [/^undetermined_reason requires nonempty text$/, () => '判定できない理由を書いてください。'],
  [/^Undetermined reason is reserved for unknown causes$/, () => '理由は「判定できない」にだけ指定できます。'],
  [/^rationale requires nonempty text$/, () => '根拠を書いてください。'],
  [/^Terminal event and time require a terminal frame$/, () => '終わった出来事には、終わりの時刻が必要です。'],
  [/^Terminal frame\/time disagrees with the annotation timeline$/, () => '終わりの時点が注釈と合いません。決め手の打球より前になっていないか確認してください。'],
  [/^Invalid deciding contact for this point$/, () => '決め手の打球にできない打球です（ポイントの外か、ダブルフォルトなのにサーブではありません）。'],
  [/^Unknown or incompatible annotated event ID: .+$/, () => '注釈にない出来事が指定されています。'],
  [/^Point identity or winner disagrees with confirmed scores$/, () => '得点の記録と合いません。'],
  [/^Invalid winner or contact court side$/, () => '得点側か打った側の値が不正です。'],
  [/^Invalid review provenance$/, () => '判定の出所が不正です。'],
  [/^Review conflict requires an unresolved human review$/, () => '得点の記録との食い違いは、未解決のまま確認する必要があります。'],
];
const SAVE_ERRORS = [
  [/^Review all shown clips\. Missing: (.+)$/, match => `表示した全クリップを判定してください。未判定: ${match[1]}`],
  [/^The review contains clips outside this session$/, () => 'このレビューの対象ではないクリップが含まれています。ページを読み込み直してください。'],
  [/^The review inputs changed\. Restart the review command$/, () => '保存済みのレビューか注釈が変わりました。端末でレビューのコマンドを起動し直してください。判定はこのブラウザに控えてあります。'],
  [/^(\S+): the review changes fields outside this page$/, match => `${match[1]}: このページで扱わない項目を変えています。`],
  [/^(\S+): reconcile the point outcome with the score$/, match => `${match[1]}: 得点の記録と食い違っています。試合のカウントと照合してください。`],
  [/^(\S+): changing a double fault requires reviewing the serve attempts$/, match => `${match[1]}: ダブルフォルトに関わる訂正には、サーブ試行の確認が必要です。`],
  [/^Point review refers to different input: (\S+)$/, match => `${match[1]}: 判定の元データが変わりました。端末でレビューのコマンドを起動し直してください。`],
  [/^Review refers to a missing clip: (\S+)$/, match => `${match[1]}: 試合にないクリップです。`],
  [/^Point review rounds must follow the review dates$/, () => 'レビューの日付が、保存済みのレビューより前です。端末の日付を確認してください。'],
  [/^Repeated clip within a point review round$/, () => '同じクリップが2回含まれています。'],
  [/^Invalid match point (\S+): (.+)$/, match => `${match[1]}: ${translateInner(match[2])}`],
  [/^Could not save the review: (.+)$/, () => 'レビューのファイルを書き込めませんでした。端末の表示を確認してください。'],
  [/^Cross-origin review saves are forbidden$/, () => '別のページからは保存できません。表示されたURLで開き直してください。'],
  [/^Send the review as application\/json$/, () => '送信の形式が違います。ページを読み込み直してください。'],
  [/validation error/, () => '送信した内容の形が、サーバの想定と違います。'],
];

function translateInner(text) {
  for (const [pattern, words] of INNER_ERRORS) {
    const match = text.match(pattern);
    if (match) return words(match);
  }
  return `判定がサーバの検査を通りませんでした（${text}）。`;
}

/** Japanese for a save failure, and the clips it names so the page can open them. */
export function explainSaveError(detail, data) {
  const text = typeof detail === 'string' ? detail : JSON.stringify(detail);
  let message = null;
  for (const [pattern, words] of SAVE_ERRORS) {
    const match = text.match(pattern);
    if (match) {
      message = words(match);
      break;
    }
  }
  const clips = data.rows.map(row => row.name).filter(name => new RegExp(`(^|[^0-9A-Za-z_])${name}($|[^0-9A-Za-z_])`).test(text));
  return {message:message ?? 'サーバが保存を受け付けませんでした。', clips, detail:text};
}
