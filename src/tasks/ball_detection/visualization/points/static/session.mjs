import { complete, inside } from "./time.mjs";

export const states = {
  unseen: "未確認",
  draft: "作業中",
  held: "保留",
  done: "確定済み",
  confirmed: "確定",
};
export const $ = (id) => document.getElementById(id);
export const text = (id, str) => ($(id).textContent = str);
export function button(label, action, cls = "") {
  const b = document.createElement("button");
  b.textContent = label;
  b.className = cls;
  b.onclick = action;
  return b;
}
let timer;
export function notify(message, err = false) {
  const el = $("toast");
  el.classList.toggle("error", err);
  el.textContent = message;
  el.hidden = false;
  clearTimeout(timer);
  timer = setTimeout(() => (el.hidden = true), err ? 7000 : 2600);
}
export async function api(path, body, method = "PUT") {
  const opts = body
    ? {
        method,
        headers: { "Content-Type": "application/json", "X-Point-Editor": "1" },
        body: JSON.stringify(body),
      }
    : {};
  const res = await fetch("/api/" + path, opts);
  if (!res.ok) {
    const reason = await res.json().catch(() => ({
      detail: "処理できませんでした。通信とサーバーを確認してください。",
    }));
    throw Error(
      Array.isArray(reason.detail)
        ? reason.detail.map((x) => x.msg).join(" / ")
        : reason.detail,
    );
  }
  return res.json();
}
export function ask(title, html, action = "") {
  const dlg = $("popup");
  text("popTitle", title);
  $("content").innerHTML = html;
  $("ok").hidden = !action;
  text("ok", action);
  dlg.returnValue = "";
  dlg.showModal();
  return new Promise((resolve) => {
    dlg.onclose = () => resolve(dlg.returnValue === "ok");
  });
}
export const url = (route, key) =>
  route + "?" + new URLSearchParams({ scene: key });
export const statusMessage = (msg, cls = "") => {
  text("sync", msg);
  $("sync").className = cls;
};
export class Session {
  constructor(entry, axis, refresh) {
    this.entry = entry;
    this.axis = axis;
    this.key = entry.key;
    this.refresh = refresh;
    this.revision = axis.doc.revision;
    this.points = axis.doc.points;
    this.check = structuredClone(axis.doc.checks[this.key]) || {
      status: "unseen",
      reason: "",
      cursor: null,
      selected: null,
    };
    this.selected =
      this.visible().find((p) => p.id === this.check.selected)?.id ?? null;
    this.defaults = { before: 1, after: 1, scene: "match" };
    this.undo = [];
    this.redo = [];
    this.edits = 0;
    this.saved = 0;
    this.sending = null;
    statusMessage(this.revision === 0 ? "未編集" : "✓ 保存済み", "ok");
  }
  focus(entry) {
    if (this.edits !== this.saved || entry.recording !== this.entry.recording)
      throw Error("保存してから同じ元動画内で切り替えてください");
    this.key = entry.key;
    this.entry = entry;
    this.axis.useWindow(entry.key);
    this.check = structuredClone(
      this.axis.doc.checks[this.key] ?? {
        status: "unseen",
        reason: "",
        cursor: null,
        selected: null,
      },
    );
    this.selected =
      this.visible().find(
        (p) => p.origin === this.key && p.phase === "draft" && !complete(p),
      )?.id ?? null;
  }
  displayPoints() {
    return this.axis.source ? this.points : this.visible();
  }
  visible() {
    return this.points.filter(
      (p) =>
        p.origin === this.key ||
        (complete(p) && p.start <= this.axis.last && p.end >= this.axis.first),
    );
  }
  active() {
    return this.points.find((p) => p.id === this.selected);
  }
  create() {
    const p = {
      id: crypto.randomUUID(),
      origin: this.key,
      start: null,
      end: null,
      ...this.defaults,
      scene: this.active()?.scene || this.defaults.scene,
      phase: "draft",
      note: "",
      marks: {},
    };
    this.selected = p.id;
    this.points.push(p);
    return p;
  }
  snapshot() {
    return structuredClone({
      key: this.key,
      points: this.points,
      check: this.check,
      selected: this.selected,
    });
  }
  change(operation, decision = false) {
    const previous = this.snapshot();
    try {
      operation();
      if (!decision) {
        this.check.status = "draft";
        this.check.reason = "";
      }
    } catch (e) {
      Object.assign(this, previous);
      notify(e.message, true);
      this.refresh();
      return false;
    }
    this.undo.push(previous);
    if (this.undo.length > 60) this.undo.shift();
    this.redo.length = 0;
    this.changed();
    return true;
  }
  async travel(redo, bind) {
    const from = redo ? this.redo : this.undo;
    if (!from.length) return;
    const step = from.at(-1);
    if (step.key !== this.key) {
      if (!(await this.flush()) || step !== from.at(-1)) return;
      bind(step.key);
    }
    const to = redo ? this.undo : this.redo;
    to.push(this.snapshot());
    Object.assign(this, from.pop());
    this.changed();
  }
  changed() {
    this.edits++;
    this.refresh();
    this.schedule();
  }
  schedule() {
    clearTimeout(this.timer);
    statusMessage("保存中…");
    this.timer = setTimeout(() => this.flush(), 320);
  }
  async flush() {
    clearTimeout(this.timer);
    if (this.sending) return this.sending;
    this.sending = this.write();
    const ok = await this.sending;
    this.sending = null;
    return ok;
  }
  async write() {
    try {
      while (this.edits !== this.saved) {
        const seq = this.edits;
        this.check.cursor = this.frame;
        this.check.selected = this.selected;
        const data = await api(url("edit", this.key), {
          dataset: this.axis.doc.dataset,
          points: this.points,
          check: this.check,
          revision: this.revision,
        });
        this.revision = data.revision;
        this.saved = seq;
        this.axis.doc.boundaries = data.boundaries;
        this.axis.doc.checks = data.checks;
        this.entry.status = this.check.status;
      }
      statusMessage(this.revision === 0 ? "未編集" : "✓ 保存済み", "ok");
      return true;
    } catch (err) {
      notify(err.message, true);
      statusMessage("保存失敗・再試行", "error");
      return false;
    }
  }
  pending() {
    return this.visible()
      .filter((p) => p.phase === "confirmed")
      .reduce((n, p) => n + this.axis.missing(p).length, 0);
  }
  async finishPair(mode) {
    const p = this.active();
    if (!complete(p) || mode === "stay") return null;
    this.defaults = { before: p.before, after: p.after, scene: p.scene };
    // Save the pair without an active selection. On resume I starts a new draft.
    this.selected = null;
    const edit = this.edits;
    this.refresh();
    if (!(await this.flush())) {
      if (edit === this.edits) {
        this.selected = p.id;
        this.refresh();
      }
      return null;
    }
    if (edit !== this.edits || this.selected) return null;
    const next =
      mode === "next" && this.axis.nextWindow(p.end, this.axis.doc.checks);
    return next
      ? { key: next[0], frame: Math.max(next[1], p.end + 1) }
      : { key: null, frame: Math.min(this.axis.hi, p.end + 1) };
  }
  edge(k, f) {
    if (this.active() && this.active().origin !== this.key) {
      notify("共有ポイントです。作成元で編集してください");
      return;
    }
    if (this.active()?.phase === "confirmed") {
      notify("「境界を修正」を押すと編集できます");
      return;
    }
    return this.change(() => {
      const p = this.active() || this.create();
      p[k] = f;
      if (complete(p) && p.start >= p.end)
        throw Error("開始を終了より前に指定してください");
      if (Object.keys(p.marks).some((key) => !inside(p, Number(key))))
        throw Error(
          "範囲外になる追加入力があります。先に入力を戻してください。",
        );
      p.phase = "draft";
    });
  }
}

export function createQueue(open) {
  let all = [],
    filtered = [],
    page = 0,
    current,
    filter;
  const fields = ["status", "scope", "subset", "search"];
  function progress() {
    const done = all.filter((e) => e.status === "done").length;
    text(
      "count",
      `確定 ${done} / ${all.length}　保留 ${all.filter((e) => e.status === "held").length}`,
    );
    $("bar").max = all.length || 1;
    $("bar").value = done;
    text("queueN", all.length);
  }
  function update() {
    const [status, scope, split, q] = fields.map((id) => $(id).value.trim());
    filtered = all.filter(
      (e) =>
        (!status ||
          (status === "pending" ? e.pending > 0 : e.status === status)) &&
        (!scope || e[scope]) &&
        (!split || e.split === split) &&
        (!q || (e.title + " " + e.key).toLowerCase().includes(q.toLowerCase())),
    );
    page = Math.max(0, Math.min(page, Math.ceil(filtered.length / 50) - 1));
    filter = JSON.stringify(fields.map((id) => $(id).value));
    const box = $("items");
    box.replaceChildren();
    for (const e of filtered.slice(page * 50, page * 50 + 50)) {
      const b = button("", () => open(e), e === current ? "active" : "");
      const h = document.createElement("strong"),
        s = document.createElement("small");
      h.textContent = (e.priority ? "◆ " : "") + e.title;
      s.textContent = [
        states[e.status],
        e.pending ? "要注釈 " + e.pending : "",
        e.local ? "元動画あり" : "",
        e.split,
        e.key.split("/").at(-1),
      ]
        .filter(Boolean)
        .join(" · ");
      if (e.local) s.className = "ok";
      b.append(h, s);
      box.append(b);
    }
    text(
      "matches",
      `${filtered.length}件　${page + 1} / ${Math.ceil(filtered.length / 50) || 1} ページ　◆ 優先 ${filtered.filter((e) => e.priority).length}件`,
    );
    if (!filtered.length) box.textContent = "該当するクリップはありません。";
    box.scrollTop = 0;
    for (const b of document.querySelectorAll("[data-page]"))
      b.disabled =
        b.dataset.page === "1"
          ? (page + 1) * 50 >= filtered.length
          : page === 0;
    progress();
  }
  $("queue").onclick = () => {
    update();
    page = Math.max(0, Math.floor(filtered.indexOf(current) / 50));
    update();
    $("list").showModal();
    $("search").focus();
    $("items").querySelector(".active")?.scrollIntoView({ block: "nearest" });
  };
  $("reset").onclick = () => {
    fields.forEach((id) => ($(id).value = ""));
    page = 0;
    update();
  };
  fields.forEach(
    (id) =>
      ($(id).oninput = () => {
        page = 0;
        update();
      }),
  );
  document.querySelectorAll("[data-page]").forEach(
    (b) =>
      (b.onclick = () => {
        page += Number(b.dataset.page);
        update();
      }),
  );
  return {
    byKey(key) {
      return all.find((e) => e.key === key);
    },
    init(items, saved) {
      all = items.sort((a, b) => Number(b.priority) - Number(a.priority));
      if (saved?.filters)
        fields.forEach((id, j) => ($(id).value = saved.filters[j] || ""));
      update();
      return (
        all.find((e) => e.key === saved?.key) ||
        filtered.find((e) => e.local && e.status === "unseen") ||
        filtered[0] ||
        all[0]
      );
    },
    set(entry) {
      current = entry;
      progress();
      const n = all.indexOf(entry);
      text(
        "rank",
        (entry.priority ? "◆ 優先　" : "") + (n + 1) + " / " + all.length,
      );
    },
    remember(s) {
      if (!s) return;
      const u = new URL(location.href);
      u.searchParams.set("clip", s.key);
      history.replaceState(null, "", u);
      localStorage.setItem(
        "point-editor:" + s.axis.doc.dataset,
        JSON.stringify({
          key: s.key,
          filters: JSON.parse(filter),
          cursor: s.frame,
        }),
      );
    },
    next(dir, unseen = false) {
      const start = all.indexOf(current);
      update();
      for (let i = 1; i < all.length; i++) {
        const item = all[(start + dir * i + all.length) % all.length];
        if (filtered.includes(item) && (!unseen || item.status === "unseen"))
          return item;
      }
    },
    sync(s) {
      for (const e of all)
        if (e.recording === s.entry.recording) {
          e.local = s.entry.local;
          const spans = Object.entries(s.axis.doc.boundaries)
            .filter(
              ([id, v]) =>
                v.clips.includes(e.key) ||
                s.points.some((p) => p.id === id && p.origin === e.key),
            )
            .map(([, value]) => value);
          e.pending = spans.reduce((v, p) => v + p.pending.length, 0);
          e.status = s.axis.doc.checks[e.key]?.status || "unseen";
        }
      s.entry.status = s.check.status;
      s.entry.pending = s.pending();
      progress();
    },
  };
}
