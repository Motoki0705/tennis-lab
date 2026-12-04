# review_v2.html

````html
<!doctype html>
<html lang="ja">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>終了原因の参照の確認（v2）</title>
<style>
  :root { color-scheme: light; --ink: #162435; --muted: #536575; --line: #d9e1e9; --paper: #fff;
          --bg: #f2f5f7; --blue: #1356bf; --blue-light: #e7f0ff; --amber: #79520d; }
  * { box-sizing: border-box; }
  body { margin: 0; background: var(--bg); color: var(--ink); font: 15px/1.55 system-ui, sans-serif; }
  header, main { max-width: 1480px; margin: auto; padding: 20px clamp(14px, 3vw, 42px); }
  header { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 12px; }
  h1, h2, h3, p { margin: 0; }
  h1 { font-size: clamp(22px, 3vw, 30px); letter-spacing: .01em; }
  h2 { font-size: 21px; line-height: 1.2; }
  h3 { font-size: 15px; }
  p { margin-top: 5px; }
  .muted { color: var(--muted); }
  main { padding-top: 0; }
  .panel { background: var(--paper); border: 1px solid var(--line); border-radius: 12px; padding: 16px; }
  .layout { display: grid; grid-template-columns: 175px minmax(0, 1fr); gap: 14px; align-items: start; }
  .workspace { display: grid; grid-template-columns: minmax(0, 1fr) minmax(290px, 340px); gap: 14px; align-items: start; }
  .stack { display: grid; gap: 12px; }
  .row { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
  .between { justify-content: space-between; }
  label, summary { font-weight: 650; }
  label > select, label > textarea { display: block; width: 100%; margin-top: 4px; }
  input, select, textarea, button { color: inherit; font: inherit; padding: 7px 9px; border: 1px solid #b8c7d7; border-radius: 7px; }
  input, select, textarea { background: var(--paper); font-weight: 400; }
  button { background: var(--paper); cursor: pointer; }
  button:hover { border-color: var(--blue); }
  button.primary { background: var(--blue); border-color: var(--blue); color: white; font-weight: 650; }
  button:disabled { cursor: default; opacity: .5; }
  :focus-visible { outline: 3px solid #3a77d8; outline-offset: 2px; }
  nav { display: grid; gap: 5px; max-height: 62vh; overflow: auto; padding: 3px; }
  nav button { display: flex; justify-content: space-between; gap: 6px; text-align: left; padding: 5px 6px; }
  nav button[aria-current="true"] { background: var(--blue-light); border-color: var(--blue); }
  .chip { background: #e9eef3; padding: 2px 8px; border-radius: 999px; color: var(--muted); font-size: 13px; }
  .reason { border-left: 3px solid #dcad5d; padding: 8px 11px; background: #fff7e7; color: var(--amber); }
  video { display: block; background: #0f1822; width: 100%; aspect-ratio: 16/9; border-radius: 8px; }
  summary { cursor: pointer; }
  .events { margin-top: 8px; max-height: 245px; overflow: auto; }
  table { width: 100%; border-collapse: collapse; font-size: 14px; }
  th, td { text-align: left; padding: 5px; border-bottom: 1px solid var(--line); }
  tr.excluded { color: var(--muted); }
  .events button { background: white; padding: 1px 5px; }
  #export-panel { margin-top: 14px; }
  #export-panel textarea { width: 100%; resize: vertical; }
  [hidden] { display: none !important; }
  @media (max-width: 1060px) { .workspace { grid-template-columns: minmax(0, 1fr); } }
  @media (max-width: 600px) { .layout { grid-template-columns: minmax(0, 1fr); } nav { grid-template-columns: repeat(2, 1fr); max-height: 150px; } }
</style>
</head>
<body>
<header>
  <div>
    <h1>終了原因の参照の確認（v2）</h1>
    <p class="muted">明治4カメラ · #3491 · 参照 v1 の信頼度 low の点と、全試合 DP が終了原因を保留した点</p>
  </div>
  <div class="row" id="progress" role="status"></div>
</header>
<main>
  <div id="editor" class="layout">
    <aside class="panel stack">
      <h3>確認するクリップ</h3>
      <nav id="clips" aria-label="確認するクリップ"></nav>
    </aside>
    <div class="workspace">
      <section class="panel stack">
        <div class="row between">
          <div class="row"><h2 id="clip-id"></h2><span class="chip" id="split"></span></div>
          <div class="row"><button type="button" id="prev">前へ</button><button type="button" id="next">次へ</button></div>
        </div>
        <video id="video" controls muted playsinline preload="metadata" aria-label="4視点の同期動画"></video>
        <div class="row">
          <label for="speed">再生速度</label>
          <select id="speed">
            <option value="1">1×</option><option value=".5">0.5×</option><option value=".25">0.25×</option>
          </select>
          <button id="back-frame" type="button" aria-label="1フレーム戻る">−1f</button>
          <button id="next-frame" type="button" aria-label="1フレーム進む">+1f</button>
          <button id="jump" type="button">確認箇所へ</button>
          <output id="frame" class="muted"></output>
        </div>
        <details open>
          <summary>V4イベント</summary>
          <div class="events">
            <table><thead><tr><th>イベント</th><th>フレーム</th><th>種別</th><th>側</th><th>status</th></tr></thead>
              <tbody id="events"></tbody>
            </table>
          </div>
          <p><label><input id="show-excluded" type="checkbox"> 採点対象外の注釈も表示</label></p>
        </details>
      </section>
      <section class="panel stack">
        <div>
          <h3>確認する理由</h3>
          <p id="target-reason" class="reason"></p>
        </div>
        <div>
          <h3>現在の参照（v1）</h3>
          <p id="draft-cause"></p>
          <p id="ref-meta" class="muted"></p>
          <p id="draft-score" class="muted"></p>
          <p id="draft-rationale"></p>
        </div>
        <p id="reason" class="reason"></p>
        <div class="row between">
          <h3>確認結果</h3>
          <button type="button" id="agree">参照に同意</button>
        </div>
        <label>原因 <select id="cause"></select></label>
        <label id="detail-label">詳細 <select id="detail"></select></label>
        <label id="unknown-label">判定不能の理由 <select id="unknown"></select></label>
        <label>決定打球 <select id="contact"></select></label>
        <label>終端イベント <select id="terminal"></select></label>
        <label>メモ <textarea id="note" rows="3" placeholder="カメラ・時刻など"></textarea></label>
        <button type="button" id="clear">この点の入力を取り消す</button>
      </section>
    </div>
  </div>
  <section id="export-panel" class="panel stack">
    <div class="row between">
      <h2>確認結果を共有</h2>
      <div class="row">
        <label for="reviewer">確認者ID</label>
        <input id="reviewer" autocomplete="off" size="13">
        <button type="button" class="primary" id="download">JSONをダウンロード</button>
        <button type="button" id="copy">要約をコピー</button>
      </div>
    </div>
    <textarea id="summary" rows="4" readonly aria-label="チャット用要約"></textarea>
    <p id="export-message" role="status" class="muted"></p>
  </section>
</main>
<script type="application/json" id="review-data">__REVIEW_DATA__</script>
<script>
"use strict";
const data = JSON.parse(document.getElementById("review-data").textContent);
const $ = id => document.getElementById(id);
const video = $("video");
const key = `tennis-terminal-cause-review-v2:${data.reference_sha256}:${data.targets_sha256}`;
const labels = {
  net_error: "ネットミス", out_long: "ロング", out_wide: "ワイド", out_both: "ロングとワイド",
  double_fault: "ダブルフォールト", unreturned: "合法打球に触れず返球なし", other: "その他", unknown: "判定不能",
  serve_ace: "サービスエース", rally_untouched: "ラリーで相手の接触なし",
  body_hit: "ボディタッチ", double_hit: "二度打ち", net_touch: "ネットタッチ",
  serve_volleyed_before_bounce: "ダイレクト", failed_to_clear_no_net: "網に触れず越えなかった",
  interference: "インターフェア", carry: "キャリー", racket_frame: "チップ",
  fixture_contact: "審判台等への接触", wrong_receiver: "レシーブ順違反",
  view_occluded: "遮蔽・見失い", clip_truncated: "映像の途中切れ", line_unclear: "ラインとの関係不明",
  net_contact_unclear: "ネット接触の有無が不明", contact_unclear: "接触の有無・種類が不明",
  point_boundary_unclear: "得点になるプレーの範囲が不明", terminal_event_missing: "決定的なイベントの注釈がない"
};
const holdLabels = {
  near_line: "着地がライン際", no_decisive_contact: "決定打球を特定できない",
  serve_restart_tracking_gap: "サーブのやり直しの区間で追跡が途切れた", tracking_gap: "ボールの追跡が途切れた",
  uncertain_contact: "接触が不確か", self_court_bounce: "打球側のコートでのバウンド",
  legal_serve_followed_by_serve: "合法なサーブの後に、またサーブがある", serve_restart_unresolved: "サーブのやり直しを解決できない",
  uncertain_landing: "着地点が不確か", out_direction_uncertain: "アウトの方向が不確か",
  same_side_or_unresolved_consecutive_contacts: "同じ側の連続接触、または解決できない連続接触", serve_contact_uncertain: "サーブの接触が不確か"
};
function targetReason(t) {
  const parts = [];
  if (t.reason.includes("low")) parts.push("参照 v1 の信頼度が low");
  if (t.reason.includes("dp_held")) parts.push(`全試合 DP（C18 の主条件）が終了原因を保留：${holdLabels[t.dp_hold] || t.dp_hold || "理由なし"}`);
  return parts.join(" / ");
}
let saved = {reviewer: "", decisions: {}};
try { saved = JSON.parse(localStorage.getItem(key)) || saved; } catch (_) {}
const decisions = saved.decisions;
let index = 0;
const empty = () => ({cause: "", detail: "", reason: "", contact: "", terminal: "", note: ""});
const current = () => data.rows[index];
const decision = row => decisions[row.point.clip_id] || empty();
const display = value => labels[value] || value;
const side = value => value == null ? "—" : (value > 0 ? "+Y" : "−Y");
const show = (id, value) => { $(id).textContent = value; };
function options(select, values, placeholder, formatter = display) {
  select.replaceChildren(new Option(placeholder, ""));
  values.forEach(value => select.add(new Option(formatter(value), value)));
}
function complete(row) {
  const form = decision(row);
  if (!data.causes.includes(form.cause)) return false;
  if (data.details[form.cause] && !data.details[form.cause].includes(form.detail)) return false;
  return form.cause !== "unknown" || data.undetermined.includes(form.reason);
}
function renderList() {
  $("clips").replaceChildren();
  data.rows.forEach((row, i) => {
    const button = document.createElement("button");
    button.type = "button";
    button.setAttribute("aria-current", i === index ? "true" : "false");
    button.append(row.point.clip_id.split("/").at(-1));
    const status = document.createElement("span");
    status.className = "muted";
    status.textContent = complete(row) ? "済" : row.split;
    button.append(status);
    button.addEventListener("click", () => load(i));
    $("clips").append(button);
  });
}
function renderOptions(form, row) {
  $("cause").value = form.cause;
  const allowed = data.details[form.cause] || [];
  $("detail-label").hidden = allowed.length === 0;
  options($("detail"), allowed, "選択してください");
  $("detail").value = form.detail;
  $("unknown-label").hidden = form.cause !== "unknown";
  $("unknown").value = form.reason;
  const events = row.events.filter(event => event.frame / row.fps >= row.start);
  const eventLabel = id => {
    const event = events.find(item => item.id === id);
    return `${id} · f${event.frame} · ${event.type}${event.in_point ? "" : " · 対象外"}`;
  };
  options($("contact"), events.filter(event => event.kind === "shot").map(event => event.id), "未特定", eventLabel);
  options($("terminal"), events.map(event => event.id), "未特定", eventLabel);
  $("contact").value = form.contact || "";
  $("terminal").value = form.terminal;
  $("note").value = form.note;
}
function renderEvents() {
  const row = current();
  const body = $("events");
  body.replaceChildren();
  row.events.filter(event => event.in_point || $("show-excluded").checked).forEach(event => {
    const tr = body.insertRow();
    if (!event.in_point) tr.className = "excluded";
    tr.insertCell().textContent = event.id;
    const cell = tr.insertCell();
    const time = event.frame / row.fps - row.start;
    if (time >= 0 && event.frame / row.fps <= row.end) {
      const button = document.createElement("button");
      button.type = "button";
      button.textContent = `f${event.frame}`;
      button.addEventListener("click", () => seek(time));
      cell.append(button);
    } else {
      cell.textContent = `f${event.frame}`;
    }
    tr.insertCell().textContent = event.type;
    tr.insertCell().textContent = side(event.side);
    tr.insertCell().textContent = event.status || "対象外";
  });
}
function load(i) {
  if (i < 0 || i >= data.rows.length) return;
  index = i;
  const row = current();
  const p = row.point;
  show("clip-id", p.clip_id);
  show("split", row.split);
  show("draft-cause", [p.terminal_cause, p.cause_detail].filter(Boolean).map(display).join(" · "));
  show("target-reason", targetReason(row.target));
  show("ref-meta", `信頼度 ${p.confidence} · 出典 ${p.provenance}`);
  show("draft-score", `手動得点 ${p.winner_team} (${side(p.winner_side)}) · 終端 ${p.terminal_event_id || "未特定"}`
    + (p.terminal_frame == null ? "" : ` (f${p.terminal_frame})`)
    + (p.winner_consistency === "conflict" ? " · 得点側の要確認" : ""));
  const [rationale, review] = p.rationale.split(" 確認点は「");
  show("draft-rationale", rationale);
  show("reason", review ? review.replace(/」。$/, "") : display(p.undetermined_reason));
  $("reason").hidden = !$("reason").textContent;
  video.src = row.video;
  video.playbackRate = Number($("speed").value);
  $("prev").disabled = i === 0;
  $("next").disabled = i === data.rows.length - 1;
  renderOptions(decision(row), row);
  renderEvents();
  renderList();
}
function seek(time) {
  video.pause();
  video.currentTime = Math.max(0, Math.min(video.duration || Infinity, time));
}
function rowsToExport() {
  return data.rows.filter(complete).map(row => {
    const p = row.point;
    const form = decision(row);
    return {
      clip_id: p.clip_id,
      point_key: p.point_key,
      match_point_key: p.match_point_key,
      terminal_cause: form.cause,
      cause_detail: form.detail || null,
      undetermined_reason: form.reason || null,
      deciding_contact_event_id: form.contact || null,
      terminal_event_id: form.terminal || null,
      note: form.note.trim()
    };
  });
}
function refreshExport() {
  const entries = rowsToExport();
  const reviewer = $("reviewer").value.trim();
  show("progress", `${entries.length} / ${data.rows.length} 件入力済み`);
  $("download").disabled = !reviewer || entries.length === 0;
  $("copy").disabled = entries.length === 0;
  $("summary").value = entries.length ? [
    `終了原因の参照の確認 v2 (${entries.length}/${data.rows.length}件)${reviewer ? " 確認者 " + reviewer : ""}`,
    ...entries.map(p => [
      p.clip_id, p.terminal_cause, p.cause_detail, p.undetermined_reason,
      p.deciding_contact_event_id ? `打球 ${p.deciding_contact_event_id}` : "決定打球未特定",
      p.terminal_event_id || "終端未特定", p.note.replace(/\s+/g, " ")
    ].filter(Boolean).join(" · "))
  ].join("\n") : "";
  try { localStorage.setItem(key, JSON.stringify({reviewer, decisions})); } catch (_) {}
}
function update(form) {
  decisions[current().point.clip_id] = form;
  renderList();
  refreshExport();
}
options($("cause"), data.causes, "未入力");
options($("unknown"), data.undetermined, "選択してください");
$("reviewer").value = saved.reviewer;
$("reviewer").addEventListener("input", refreshExport);
$("prev").addEventListener("click", () => load(index - 1));
$("next").addEventListener("click", () => load(index + 1));
$("speed").addEventListener("change", () => { video.playbackRate = Number($("speed").value); });
$("back-frame").addEventListener("click", () => seek(video.currentTime - 1 / current().fps));
$("next-frame").addEventListener("click", () => seek(video.currentTime + 1 / current().fps));
$("jump").addEventListener("click", () => {
  const row = current();
  seek((row.point.terminal_frame ?? row.point.evidence.frames.at(-1)) / row.fps - row.start);
});
video.addEventListener("timeupdate", () => {
  const row = current();
  show("frame", `f${Math.round((video.currentTime + row.start) * row.fps)}`);
});
$("show-excluded").addEventListener("change", renderEvents);
$("agree").addEventListener("click", () => {
  const p = current().point;
  const form = {
    cause: p.terminal_cause, detail: p.cause_detail || "", reason: p.undetermined_reason || "",
    contact: p.deciding_contact_event_id || "",
    terminal: p.terminal_event_id || "", note: decision(current()).note
  };
  update(form);
  renderOptions(form, current());
});
$("cause").addEventListener("change", () => {
  const form = {...empty(), cause: $("cause").value, note: $("note").value};
  update(form);
  renderOptions(form, current());
});
for (const [id, field] of [["detail", "detail"], ["unknown", "reason"], ["contact", "contact"], ["terminal", "terminal"], ["note", "note"]]) {
  $(id).addEventListener("input", () => update({...decision(current()), [field]: $(id).value}));
}
$("clear").addEventListener("click", () => {
  delete decisions[current().point.clip_id];
  renderOptions(empty(), current());
  renderList();
  refreshExport();
});
$("download").addEventListener("click", () => {
  const body = {
    schema: "tennis_point_outcome_review", version: 2,
    reference_sha256: data.reference_sha256, targets_sha256: data.targets_sha256,
    reviewer_id: $("reviewer").value.trim(), points: rowsToExport()
  };
  const url = URL.createObjectURL(new Blob([JSON.stringify(body, null, 2) + "\n"], {type: "application/json"}));
  const link = document.createElement("a");
  link.href = url;
  link.download = "terminal_cause_gt.review.v2.json";
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
  show("export-message", `${body.points.length} 件をJSONに出力しました。`);
});
$("copy").addEventListener("click", async () => {
  try {
    await navigator.clipboard.writeText($("summary").value);
    show("export-message", "確認結果をコピーしました。");
  } catch (_) {
    $("summary").focus();
    $("summary").select();
    show("export-message", "選択した要約をコピーしてください。");
  }
});
if (data.rows.length) load(0);
else $("editor").hidden = true;
refreshExport();
</script>
</body>
</html>

````
