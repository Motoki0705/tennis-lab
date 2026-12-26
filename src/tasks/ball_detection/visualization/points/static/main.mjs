import { fillIcons } from "/shared/icons.mjs";
import { Axis, Timeline, clamp, clock, inside, complete } from "./time.mjs";
import {
  Session,
  $,
  text,
  notify,
  ask,
  api,
  url,
  createQueue,
} from "./session.mjs";
import { Player, imageUrl } from "./player.mjs";
import { onStage, render, guide, str } from "./panel.mjs";

let s = null,
  a = null,
  opening = false,
  labeling = false,
  acquiring = "",
  navTimer,
  dragTimer,
  ghost;
const errorKey = (entry) => "source-error:" + entry.recording;
const player = new Player($, onFrame, mark, notify);
const queue = createQueue(open);
player.onPause = () => {
  if (s && !opening) {
    clearTimeout(compareTimer);
    compareTimer = setTimeout(compare, 180);
  }
};
const timeline = new Timeline($("track"), $("tip"), {
  axis: () => a,
  active: () => s?.active(),
  zoom,
  redraw,
  scrub,
});
fillIcons();
const sessionKey = (digest) => "point-editor:" + digest;
async function boot() {
  try {
    const { items, digest } = await api("list");
    const saved = JSON.parse(
      localStorage.getItem(sessionKey(digest)) || "null",
    );
    const key = new URLSearchParams(location.search).get("clip");
    const initial = queue.init(items, saved);
    const entry = items.find((e) => e.key === key) || initial;
    if (!entry) throw Error("対象のクリップがありません");
    await open(entry, entry.key === saved?.key ? saved.cursor : null);
  } catch (error) {
    text("empty", error.message);
    notify(error.message, true);
  }
}
async function open(entry, resume = null, retry = false) {
  if (opening || !entry) return;
  opening = true;
  if (s && !(await s.flush())) {
    opening = false;
    return;
  }
  player.pause();
  if (s) queue.sync(s);
  $("list").close();
  clearTimeout(dragTimer);
  clearTimeout(navTimer);
  ghost = null;
  clearTimeout(compareTimer);
  $("strip").replaceChildren();
  player.reset();
  $("panel").inert = true;
  document.querySelector("main").inert = true;
  try {
    const data = await api(
      url("open", entry.key) + (retry ? "&retry=true" : ""),
    );
    a = new Axis(data);
    s = new Session(entry, a, refresh);
    labeling = false;
    const cursor =
      resume ?? s.check.cursor ?? a.candidates[0]?.[0] ?? a.target[0];
    const frame = clamp(cursor, a.lo, a.hi);
    s.frame = frame;
    entry.local = a.source;
    if (a.source) sessionStorage.removeItem(errorKey(entry));
    else a.failed = sessionStorage.getItem(errorKey(entry));
    if (!a.pts.length) text("time", "—");
    queue.set(entry);
    queue.sync(s);
    $("panel").scrollTop = 0;
    refresh();
    if (a.pts.length) await player.open(s.key, a, frame);
    else text("empty", a.issue || "元動画を指定して再照合してください");
    queue.remember(s);
    if (a.issue || a.failed) notify(a.issue || a.failed, true);
  } catch (err) {
    s = null;
    a = null;
    text("empty", err.message);
    notify(err.message, true);
  } finally {
    opening = false;
    $("panel").inert = false;
    document.querySelector("main").inert = false;
  }
}
function redraw() {
  if (!a || !s) return;
  const p = s.active(),
    items = s.visible();
  timeline.draw(
    a,
    s.frame,
    ghost ? items.map((x) => (x === p ? ghost : x)) : items,
    ghost || p,
  );
  text(
    "range",
    clock(a.time(a.left)).slice(0, -2) +
      " – " +
      clock(a.time(a.right)).slice(0, -2),
  );
}
function refresh() {
  if (!s) return;
  render(s, player, labeling, {
    setEdge,
    select,
    seek,
    suggest,
    busy: acquiring === s.entry.recording,
  });
  redraw();
}
function seek(f) {
  if (a && Number.isFinite(f)) return player.seek(f);
}
let compareTimer;
function compare() {
  clearTimeout(compareTimer);
  const strip = $("strip");
  if ($("compare").hidden || !s || !player.image || player.playing) {
    strip.replaceChildren();
    return;
  }
  const interval = Number($("interval").value);
  const frame = s.frame;
  strip.replaceChildren(
    ...Array.from({ length: 7 }, (_, i) => {
      const n = frame + (i - 3) * interval;
      const btn = document.createElement("button");
      if (n < a.lo || n > a.hi) {
        btn.disabled = true;
        return btn;
      }
      btn.classList.toggle("active", n === frame);
      btn.onclick = () => seek(n);
      const img = new Image();
      img.alt = str(n);
      img.src = imageUrl(s.key, n);
      const tag = document.createElement("span");
      tag.textContent = str(n);
      btn.append(img, tag);
      return btn;
    }),
  );
}
$("interval").onchange = compare;
$("inspect").onclick = () => {
  $("compare").hidden = !$("compare").hidden;
  $("inspect").setAttribute("aria-pressed", String(!$("compare").hidden));
  compare();
  requestAnimationFrame(() => player.draw());
};
function onFrame(f) {
  clearTimeout(compareTimer);
  if (!$("compare").hidden) compareTimer = setTimeout(compare, 140);

  s.frame = f;
  a.reveal(f);
  onStage(s, player, labeling);
  redraw();
  clearTimeout(navTimer);
  navTimer = setTimeout(() => queue.remember(s), 400);
}
function scrub(f, k, final) {
  clearTimeout(dragTimer);
  if (k !== "seek") {
    ghost = { ...s.active(), [k]: f };
    redraw();
  }
  if (!final) {
    dragTimer = setTimeout(() => seek(f), 35);
    return;
  }
  ghost = null;
  if (k !== "seek") setEdge(k, f, true);
  else seek(f);
}
function zoom(amount, f = s.frame) {
  a.zoom(amount, f);
  redraw();
}
async function navigate(dir, unseen = false) {
  if (!s || !(await s.flush())) return;
  queue.sync(s);
  const to = queue.next(dir, unseen);
  if (!to) {
    notify(
      unseen ? "絞り込み範囲の未確認はありません" : "ほかの候補がありません",
    );
    $("queue").click();
    return;
  }
  await open(to);
}
function select(p) {
  player.pause();
  s.selected = p.id;
  if (p.phase !== "confirmed") labeling = false;
  refresh();
  seek(p.start ?? p.end ?? s.frame);
}
function focusTab(ball) {
  player.pause();
  labeling = ball;
  $("panel").scrollTop = 0;
  refresh();
  if (ball && s.active()?.phase === "confirmed" && a.source) nextMissing(true);
}
function add() {
  if (!s) return;
  player.pause();
  labeling = false;
  const empty = s
    .visible()
    .find((x) => x.start == null && x.end == null && x.phase === "draft");
  if (empty) {
    select(empty);
    return;
  }
  s.change(() => s.create());
  $("panel").scrollTop = 0;
}
function suggest(l, r) {
  const existing = s
    .visible()
    .find(
      (x) =>
        inside(x, l) ||
        inside(x, r) ||
        (complete(x) && l <= x.start && x.end <= r),
    );
  if (existing) {
    select(existing);
    notify("重なる既存ポイントを選びました");
    return;
  }
  player.pause();
  s.change(() => {
    let p = s.active();
    if (!p || p.start != null || p.end != null || p.phase !== "draft")
      p = s.create();
    p.start = l;
    p.end = r;
  });
  seek(l);
}
function setEdge(k, f = player.displayed, jump = false) {
  if (!s || labeling || f == null) return;
  if (!jump && !player.ready) {
    notify("表示が切り替わってから指定してください");
    return;
  }
  if (f < a.lo || f > a.hi) {
    notify("映像の範囲外です");
    return;
  }
  player.pause();
  s.edge(k, f);
  if (jump) seek(f);
}
function settings(k, v) {
  if (s.active()?.phase === "confirmed") return;
  s.change(() => {
    const p = s.active() || s.create();
    p[k] = v;
  });
}
function through() {
  const p = s.active();
  if (!complete(p)) return;
  if (player.playing && player.range) {
    player.pause();
    return;
  }
  const extent = a.extent(p);
  if (extent[0] < a.left || extent[1] > a.right) {
    a.left = Math.min(extent[0], a.first);
    a.right = Math.max(extent[1], a.last);
    redraw();
  }
  player.play(extent);
}
async function confirmPoint() {
  const p = s.active();
  if (!complete(p) || labeling) return;
  if (p.origin !== s.key) {
    const original = queue.byKey(p.origin);
    if (!original) return notify("作成元のクリップが一覧にありません", true);
    await open(original, p.start);
    if (s?.key === original.key) {
      const shared = s.points.find((item) => item.id === p.id);
      if (shared) select(shared);
    }
    return;
  }
  if (!player.ready)
    return notify("映像の読み込みが終わってから確定してください");
  player.pause();
  if (p.phase === "confirmed") {
    s.change(() => {
      p.phase = "draft";
    });
    return;
  }
  if (!a.source) {
    source();
    return;
  }
  if (p.start >= p.end) {
    notify("終了を開始より後に指定してください", true);
    return;
  }
  if (
    s.points.some(
      (x) =>
        x !== p &&
        x.phase === "confirmed" &&
        x.start <= p.end &&
        x.end >= p.start,
    )
  ) {
    notify(
      "確定済みのポイントと重なります。既存のポイントを確認してください。",
      true,
    );
    return;
  }
  if (p.end < a.first || p.start > a.last) {
    notify("元クリップに重なる区間を指定してください", true);
    return;
  }
  s.change(() => {
    p.phase = "confirmed";
  });
  if (await s.flush()) {
    const n = a.missing(p).length;
    notify(
      "境界を確定しました　" + (n ? "追加の注釈 " + n + " コマ" : "注釈済み"),
    );
  }
}
async function finish() {
  if ($("finish").disabled || opening) return;
  player.pause();
  s.change(() => {
    s.check.status = "done";
    s.check.reason = "";
  }, true);
  if (await s.flush()) {
    queue.sync(s);
    await navigate(1, true);
  }
}
async function park(point = false) {
  player.pause();
  const p = s.active();
  const dialog = ask(
    point ? "ポイントを保留" : "クリップを保留",
    `<p>確定した区間と下書きは残ります。</p>
   <select id="reason" aria-label="保留理由"><option>元動画に開始が映っていない</option><option>元動画に終了が映っていない</option><option>編集でプレーの途中が欠けている</option><option>元動画を取得できない</option><option>生きたボールがない</option><option>リプレイ・重複</option><option>境界を判断できない</option><option>その他</option></select>
   <textarea id="message" rows="3" maxlength="380" placeholder="補足（任意）"></textarea>`,
    point ? "このポイントを保留" : "保留して次へ",
  );
  if (!a.source) $("reason").selectedIndex = 3;
  if (!(await dialog)) return;
  const reason = [$("reason").value, $("message").value.trim()]
    .filter(Boolean)
    .join("　");
  s.change(() => {
    if (point) {
      p.phase = "held";
      p.note = reason;
    } else {
      s.check.status = "held";
      s.check.reason = reason;
    }
  }, !point);
  if ((await s.flush()) && !point) await navigate(1, true);
}
async function source() {
  player.pause();
  const entry = s.entry,
    available = a.source;
  const can = a.canFetch && !a.issue && !available;
  const result = ask(
    "元動画の確認",
    `<p id="aboutSource"></p>
    <p id="fileName"></p>
    <p>手元に元のMP4がある場合は、保存先の sources フォルダーに上記の名前で置いて再照合できます。映像が異なる場合は安全のため座標を移しません。</p>
    <button type="button" id="checkAgain">ファイルを再照合</button>`,
    can ? "この動画を取得して照合" : "",
  );
  text("fileName", "sources/" + entry.recording + ".mp4");
  text(
    "aboutSource",
    available
      ? "✓ 当時の動画と照合済み。元動画 " +
          a.pts.length.toLocaleString() +
          " コマ。"
      : a.issue ||
          a.failed ||
          "保存済みのクリップを表示中です。元動画を開くと前後の映像まで移動できます。" +
            (can ? " YouTubeからこの1本の映像のみを取得します。" : ""),
  );
  $("checkAgain").onclick = () => {
    $("popup").close();
    open(entry, s.frame, true);
  };
  if (!(await result)) return;
  if (acquiring) return notify("取得中の動画があります");
  acquiring = entry.recording;
  refresh();
  const started = Date.now();
  const ticker = setInterval(() => {
    if (s?.entry.recording === entry.recording)
      text(
        "source",
        "取得中 " + Math.floor((Date.now() - started) / 1000) + "秒",
      );
  }, 1000);
  notify("元動画を取得中です。別のクリップも点検できます。");
  try {
    await api(url("acquire", entry.key), {}, "POST");
    entry.local = true;
    if (s?.entry.recording === entry.recording && !opening)
      await open(s.entry, s.frame, true);
    notify("元動画の照合が完了しました");
  } catch (err) {
    sessionStorage.setItem(errorKey(entry), err.message);
    if (s?.entry.recording === entry.recording) a.failed = err.message;
    notify(entry.recording + "　" + err.message, true);
  } finally {
    clearInterval(ticker);
    acquiring = "";
    refresh();
  }
}

function nextMissing(first = false) {
  const p = s?.active();
  if (p?.phase !== "confirmed" || !a.source) return;
  const todo = a.missing(p);
  if (!todo.length) {
    notify("このポイントは注釈済みです");
    return;
  }
  seek(first ? todo[0] : (todo.find((f) => f > s.frame) ?? todo[0]));
}
function mark(m) {
  const f = s.frame,
    p = s.active();
  if (
    !player.ready ||
    !labeling ||
    !a.source ||
    p?.phase !== "confirmed" ||
    !inside(p, f)
  )
    return;
  player.pause();
  s.change(() => {
    if (m.kind === "reset") delete p.marks[f];
    else p.marks[f] = m;
  }, true);
  if ($("auto").checked && m.kind !== "reset") nextMissing();
}
async function absent() {
  const p = s.active(),
    l = s.frame;
  if (!inside(p, l)) return;
  player.pause();
  if (
    await ask(
      "生きた球なしをまとめて入力",
      `<p>現在の f${l} から指定した終了コマまで、要注釈のフレームだけを対象にします。球拾いや打ち直しの待ち時間に使います。</p>
    <label>終了コマ　<input required type="number" id="absenceEnd" min="${l}" max="${p.end}" value="${l}"></label>`,
      "要注釈のコマに適用",
    )
  ) {
    const end = $("absenceEnd").valueAsNumber;
    s.change(() => {
      for (const f of a.missing(p))
        if (l <= f && f <= end) p.marks[f] = { kind: "no_active_ball" };
    }, true);
    nextMissing();
  }
}
async function download(pending) {
  const p = s.active(),
    key = s.key;
  player.pause();
  if (!(await s.flush())) return;
  const b = $(pending ? "extra" : "export");
  b.disabled = true;
  const label = b.textContent;
  b.textContent = "作成中…";
  try {
    const res = await fetch(
      "/api/" +
        url("export", key) +
        "&pid=" +
        p.id +
        "&revision=" +
        s.revision +
        "&pending=" +
        pending,
    );
    if (!res.ok) throw Error((await res.json()).detail);
    const href = URL.createObjectURL(await res.blob());
    const link = document.createElement("a");
    link.download = (pending ? "pending-" : "point-") + p.id + ".zip";
    link.href = href;
    link.click();
    setTimeout(() => URL.revokeObjectURL(href), 30000);
  } catch (e) {
    notify(e.message, true);
  } finally {
    b.textContent = label;
    b.disabled = false;
    refresh();
  }
}
const click = (id, fn) =>
  ($(id).onclick = () => {
    if (s && !opening) fn();
  });
click("boundary", () => focusTab(false));
click("annotation", () => focusTab(true));
click("earlier", () => seek(a.move(s.frame, -10)));
click("later", () => seek(a.move(s.frame, 10)));
click("all", () => {
  a.left = a.lo;
  a.right = a.hi;
  redraw();
});
click("fit", () => {
  a.fit();
  if (s.frame < a.left || s.frame > a.right) seek(a.first);
  redraw();
});
click("out", () => zoom(1.6));
click("in", () => zoom(0.6));
click("match", () => settings("scene", "match"));
click("practice", () => settings("scene", "practice"));
click("add", add);
click("confirm", confirmPoint);
click("through", through);
click("repeat", () =>
  $("repeat").setAttribute(
    "aria-pressed",
    $("repeat").getAttribute("aria-pressed") !== "true",
  ),
);
click("finish", finish);
click("park", () => park(true));
click("hold", () => park());
click("undo", () => s.travel(false));
click("redo", () => s.travel(true));
click("sync", () => s.flush());
click("source", source);
click("large", () => {
  document.body.classList.toggle("focus");
  requestAnimationFrame(() => player.draw());
});
click("nextMissing", () => nextMissing());
click("absent", absent);
click("export", () => download(false));
click("extra", () => download(true));
click("remove", async () => {
  const p = s.active();
  player.pause();
  if (!p) return;
  if (
    !(await ask(
      "ポイントを削除",
      "<p>共有する他のクリップからも境界と追加入力を外します。元の注釈は残ります。保存済みの版は退避します。</p>",
      "削除する",
    ))
  )
    return;
  s.change(() => {
    s.points = s.points.filter((x) => x !== p);
    s.selected = s.visible()[0]?.id || null;
  });
});
$("help").onclick = () => {
  player.pause();
  ask("ポイント編集ガイド", guide);
};
$("frame").onchange = () => {
  seek($("frame").valueAsNumber);
  $("frame").blur();
};
for (const id of ["before", "after"])
  $(id).onchange = () => {
    if ($(id).value === "" || !$(id).checkValidity()) {
      notify("0〜10秒を0.1秒単位で指定してください");
      refresh();
      return;
    }
    settings(id, $(id).valueAsNumber);
  };
document
  .querySelectorAll("[data-close]")
  .forEach((b) => (b.onclick = () => b.closest("dialog").close()));
document
  .querySelectorAll("[data-step]")
  .forEach((b) => (b.onclick = () => seek(s.frame + Number(b.dataset.step))));
document
  .querySelectorAll("[data-nav]")
  .forEach((b) => (b.onclick = () => navigate(Number(b.dataset.nav))));
document
  .querySelectorAll("[data-kind]")
  .forEach((b) => (b.onclick = () => mark({ kind: b.dataset.kind })));
window.addEventListener("keydown", (e) => {
  if (!s || opening || document.querySelector("dialog[open]") || e.isComposing)
    return;
  if (e.target.matches("input,textarea,select")) {
    if (e.key === "Enter" || e.key === "Escape") e.target.blur();
    return;
  }
  const k = e.key.toLowerCase();
  if (e.ctrlKey || e.metaKey) {
    if (k === "z") {
      e.preventDefault();
      s.travel(e.shiftKey);
    }
    if (k === "s") {
      e.preventDefault();
      s.flush();
    }
    return;
  }
  if (e.altKey) return;
  const ops = {
    " ": () => player.toggle(),
    arrowleft: () => seek(e.shiftKey ? a.move(player.f, -1) : player.f - 1),
    arrowright: () => seek(e.shiftKey ? a.move(player.f, 1) : player.f + 1),
    i: () => setEdge("start"),
    o: () => setEdge("end"),
    n: add,
    p: through,
    "[": () => seek(s.active()?.start),
    "]": () => seek(s.active()?.end),
    t: () => $("inspect").click(),
    b: () => $("mark").click(),
    f: () => $("large").click(),
    "?": () => $("help").click(),
    h: () => park(),
    enter: () => (e.shiftKey ? finish() : confirmPoint()),
    escape: () => {
      if (document.body.classList.contains("focus")) $("large").click();
      player.pause();
    },
    "+": () => zoom(0.6),
    "-": () => zoom(1.6),
  };
  if (labeling)
    Object.assign(ops, {
      tab: () => nextMissing(),
      x: () => mark({ kind: "out_of_frame" }),
      v: () => mark({ kind: "no_active_ball" }),
      c: () => mark({ kind: "occluded" }),
    });
  if (Object.hasOwn(ops, k)) {
    e.preventDefault();
    if (!e.repeat || k.startsWith("arrow")) ops[k]();
  }
});
window.addEventListener("beforeunload", (e) => {
  if (s && s.edits !== s.saved) {
    e.preventDefault();
    e.returnValue = true;
  }
});
window.addEventListener("blur", () => {
  player.pause();
  if (s && s.edits !== s.saved) s.flush();
});
document.addEventListener("visibilitychange", () => {
  if (document.hidden) player.pause();
});
boot();
