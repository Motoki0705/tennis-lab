import { $, button, text, states } from "./session.mjs";
import { complete, clock, inside } from "./time.mjs";
import { imageUrl } from "./player.mjs";

export const types = {
  observed: "位置あり",
  no_active_ball: "生きた球なし",
  occluded: "遮蔽",
  occlusion_estimated: "遮蔽推定",
  out_of_frame: "画面外",
  unresolved: "位置未確定",
  interpolated: "補間",
};
export const str = (f) => (f == null ? "未指定" : "f" + f);
export const rangeText = (p) => str(p.start) + " – " + str(p.end);
export const duration = (a, p) =>
  (a.time(p.end) - a.time(p.start) + 1 / a.fps).toFixed(2) + " 秒";

export function onStage(s, player, labeling) {
  const f = player.displayed,
    a = s.axis,
    p = s.active();
  if (f == null) return;
  const old = a.labels.get(f),
    manual = p?.marks[f];
  const balls = manual
    ? [[manual.kind, manual.kind === "observed" ? [manual.x, manual.y] : null]]
    : old?.balls || [];
  const kind =
    balls.map(([k]) => types[k]).join("・") ||
    (old?.usable ? "球登録なし" : "未注釈");
  player.positions = balls;
  text("time", clock(a.time(f)));
  $("time").title = a.source ? "元動画の先頭から" : "元クリップの先頭から";
  if (document.activeElement !== $("frame")) $("frame").value = f;
  const saved = f >= a.first && f <= a.last;
  text(
    "zone",
    (saved ? "元クリップ  f" + (f - a.first) : "元動画") +
      (inside(p, f) ? "  ·  区間内" : ""),
  );
  text("ball", kind);
  $("ball").className = manual ? "ok" : !old?.usable ? "warn" : "";
  $("currentMark").textContent =
    str(f) +
    "　" +
    kind +
    "\n" +
    (manual
      ? "追加入力"
      : old?.usable
        ? "既存の注釈"
        : inside(p, f)
          ? "追加の注釈が必要です"
          : "対象区間の外です");
  $("frame").min = a.lo;
  $("frame").max = a.hi;
  const canMark =
    labeling && p?.phase === "confirmed" && inside(p, f) && a.source;
  player.setAim(canMark);
  $("strip").hidden = player.playing;
  for (const b of document.querySelectorAll("[data-kind]"))
    b.disabled = !canMark || (b.dataset.kind === "reset" && !manual);
  $("absent").disabled = !canMark;
}

function edgeBox(key, k, title, hot, p, fn) {
  const div = document.createElement("div");
  div.className = "edge";
  const f = p?.[k];
  const pick = button("", () => fn.setEdge(k));
  pick.innerHTML = title + " <kbd>" + hot + "</kbd>";
  pick.disabled = p?.phase === "confirmed" || (p && p.origin !== key);
  const shot = button("", () => fn.seek(f), "stamp");
  shot.title = title + "位置に移動";
  if (f == null) {
    shot.disabled = true;
    shot.textContent = "現在のコマを指定";
  } else {
    const img = document.createElement("img");
    img.src = imageUrl(key, f);
    img.alt = title + "のコマ";
    const tag = document.createElement("em");
    tag.textContent = str(f);
    shot.append(img, tag);
  }
  const line = document.createElement("div");
  line.className = "line";
  for (const d of [-1, 1]) {
    const b = button(d < 0 ? "−1コマ" : "＋1コマ", () =>
      fn.setEdge(k, f + d, true),
    );
    b.disabled = f == null || p.phase === "confirmed" || p.origin !== key;
    line.append(b);
  }
  div.append(pick, shot, line);
  return div;
}

export function render(s, player, labeling, fn) {
  const a = s.axis,
    p = s.active(),
    locked = p?.phase === "confirmed",
    shared = !!p && p.origin !== s.key;
  const list = s.visible();
  text("split", s.entry.split);
  text("video", s.entry.recording);
  text("title", s.entry.title);
  $("title").title = s.entry.title;
  text(
    "state",
    a.windows.findIndex((w) => w[0] === s.key) +
      1 +
      "/" +
      a.windows.length +
      "　" +
      states[s.check.status],
  );
  $("source").textContent = fn.busy
    ? "取得中…"
    : a.source
      ? "✓ 元動画"
      : "元動画を開く";
  $("source").className = a.source ? "ok" : "warn";
  $("source").disabled = fn.busy;
  $("undo").disabled = !s.undo.length;
  $("redo").disabled = !s.redo.length;
  const displayed = s.displayPoints();
  text("amount", displayed.length || "");
  $("points").replaceChildren(
    ...displayed.map((item, index) => {
      const b = button(
        "P" + (index + 1),
        () => fn.select(item),
        item === p ? "active" : "",
      );
      const time = document.createElement("small");
      time.textContent = rangeText(item);
      const status = document.createElement("span");
      status.textContent =
        item.phase === "confirmed"
          ? a.missing(item).length
            ? "境界確定"
            : "注釈済"
          : states[item.phase];
      if (item.phase === "confirmed") status.className = "ok";
      b.append(time, status);
      return b;
    }),
  );
  $("boundary").classList.toggle("active", !labeling);
  $("annotation").classList.toggle("active", labeling);
  $("labels").hidden = !labeling;
  $("edit").hidden = labeling;
  $("advanceRow").hidden = labeling;
  $("candidates").replaceChildren();
  if (!labeling && a.candidates.length) {
    const head = document.createElement("small");
    head.textContent = "球の記録から下書き（境界は要確認）";
    $("candidates").append(head, document.createElement("br"));
    a.candidates.forEach(([l, r], i) => {
      const b = button(
        String.fromCharCode(65 + i) + "　" + duration(a, { start: l, end: r }),
        () => fn.suggest(l, r),
      );
      b.title = "f" + l + " – f" + r + " を編集";
      $("candidates").append(b);
    });
  }
  $("edges").replaceChildren(
    edgeBox(s.key, "start", "開始", "I", p, fn),
    edgeBox(s.key, "end", "終了", "O", p, fn),
  );
  const practice = (p?.scene ?? s.defaults.scene) === "practice";
  $("practice").classList.toggle("active", practice);
  $("match").classList.toggle("active", !practice);
  text(
    "rule",
    practice
      ? "ラリーを始めるトスから、練習内容に応じた終了まで。"
      : "トスで球が手を離れたコマから、ポイントの決着まで。",
  );
  $("before").value = p?.before ?? s.defaults.before;
  $("after").value = p?.after ?? s.defaults.after;
  for (const id of ["before", "after", "practice", "match"])
    $(id).disabled = locked || shared;
  $("remove").disabled = !p || shared;
  $("through").disabled = !complete(p);
  $("finish").disabled =
    !list.length ||
    !list.every((x) => x.phase === "confirmed") ||
    s.check.status === "done";
  $("park").disabled = !p || locked || shared;
  let open = complete(p);
  const pending = open ? a.missing(p) : [];
  const n = s.pending();
  text("todo", n ? String(n) : "");
  $("coverage").innerHTML = open
    ? "<b>" +
      duration(a, p) +
      "</b>　" +
      (p.end - p.start + 1) +
      " コマ<br>注釈あり " +
      (p.end - p.start + 1 - pending.length) +
      '　<span class="warn">要注釈 ' +
      pending.length +
      "</span>"
    : !a.source
      ? "保存済み映像で下書きできます。前後の確認・確定には元動画を開いてください。"
      : "I で開始、O で終了。下書きは一覧から選び直せます。";
  if (open && a.source) {
    const [l, r] = a.extent(p);
    $("coverage").innerHTML += "<br>余白込み　" + str(l) + " – " + str(r);
    if (l === 0 || r === a.hi)
      $("coverage").innerHTML +=
        '<br><span class="warn">元動画の端です。余白と決着を確認</span>';
  }
  $("confirm").disabled = !open;
  $("confirm").innerHTML = locked
    ? "境界を修正"
    : a.source
      ? "境界を確定 <kbd>Enter</kbd>"
      : "元動画を開いて確定へ";
  if (shared) text("confirm", "共有ポイント · 作成元で編集 ↗");
  $("confirm").className = locked ? "wide" : "primary wide";
  text(
    "summary",
    !locked
      ? "先にポイントの境界を確定してください。"
      : !a.source
        ? "元動画を開くと注釈できます。"
        : pending.length
          ? "残り " +
            pending.length +
            " / " +
            (p.end - p.start + 1) +
            " コマ　·　" +
            duration(a, p)
          : "✓ このポイントの注釈は完了です",
  );
  $("nextMissing").disabled = !locked || !pending.length || !a.source;
  $("files").hidden = !locked || !a.source;
  $("extra").disabled = !pending.length;
  const reasons = [
    s.check.status === "held" ? "クリップ保留　" + s.check.reason : "",
    p?.note ? "ポイント　" + p.note : "",
    a.issue || a.failed,
  ].filter(Boolean);
  $("holdNote").hidden = !reasons.length;
  text("holdNote", reasons.join("\n"));
  for (const id of ["earlier", "later", "all"]) $(id).disabled = !a.source;
  onStage(s, player, labeling);
  player.draw();
}

export const guide = `<h3>最初に元動画の前後を確認</h3>
<p>青い帯が保存範囲です。元動画の照合後に「−10秒」「＋10秒」で範囲外へ進めます。トスや決着が元動画にも映っていない場合は理由を選んで保留します。</p>
<h3>1ポイントずつ区間を作る</h3>
<p>試合はトスで球が手を離れた最初のコマから、ポイントの決着が分かるコマまで。フォルト・レットの打ち直しは同じポイント内に残し、待ち時間は「生きた球なし」。ダブルフォルトは決着とします。練習はラリーを始めるトスを基準に、映像に合わせて終了を選びます。</p>
<p>前後の余白は各1秒から調整できます。余白は注釈対象外です。球が隠れた時やロブで画面外に出た時はラリーをつなぎ、スコアやサーバーが変わったら次のポイントを追加します。候補は既存の球の記録を使った目安です。</p>
<h3>生きたボールを記録</h3>
<p>境界を確定したら「球を注釈」でオレンジの要注釈へ。クリックで中心を指定。遮蔽や画面外では座標を推測せず、球拾い・予備球・トス前の球つきは「生きた球なし」。追加分を後で作業することもできます。既存の記録は原本に残ります。</p>
<h3>元動画を連続して編集</h3>
<p>上のバーは元動画全体です。番号をクリックするか 1〜5 で元クリップへ移動。下のバーは前後を含む拡大表示です。元動画の取得前は番号から保存映像を切り替えられます。</p>
<p>新しい区間を I → O で指定すると下書きを保存し、次の未完了クリップへ進みます。「直後から続ける」は同じ映像の次のポイント向けです。修正や境界の確定は右の一覧で選び直します。高速化中も操作できます。</p>
<h3>キー操作</h3><p>Space 再生・停止　← → 1コマ　Shift ＋ ← → 1秒<br>I 開始　O 終了　N 別ポイント　P 余白込み再生<br>［ ］ 境界に移動　B マーカー　F 映像を拡大　T 前後を比較<br>Enter 境界確定　Shift ＋ Enter 点検完了・次へ<br>H 保留　Ctrl ＋ Z 元に戻す　Ctrl ＋ S 保存<br>球の注釈中は Tab 次の要注釈　X 画面外　C 遮蔽　V 生きた球なし</p>`;
