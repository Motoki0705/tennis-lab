import { loadBitmap } from "./playback.mjs";
import { Marks } from "./marks.mjs";
import { jumpTarget, pointKinds } from "./review.mjs";
const $ = (id) => document.getElementById(id);
const groups = [
  ["observed", "観測", "#14795f"],
  ["interpolated", "補間", "#db920c"],
  ["estimate", "推定", "#9561bf"],
  ["unresolved", "不明", "#c34b47"],
  ["out_of_frame", "画面外", "#708292"],
  ["empty_target", "空欄", "#b8c7cb"],
  ["multiple", "複数", "#3864c0"],
  ["context", "文脈", "#e4e9e8"],
  ["unreviewed", "未確認", "#635650"],
];

// The strip describes annotations, independent of the training mask.
function track(review) {
  const length = review.counts.frames;
  const flags = new Uint8Array(length);
  groups.forEach(([key], i) => {
    const keys =
      key === "estimate" ? ["estimated", "occlusion_estimated", "candidate_supported"] : [key];
    for (const kind of keys) for (const frame of review.positions[kind] || []) flags[frame] = i;
  });
  const legend = $("quality-summary"),
    lane = $("quality-track");
  lane.setAttribute("aria-valuemax", String(length - 1));
  legend.replaceChildren();
  const colors = [];
  const counts = groups.map(() => 0);
  for (let i = 0; i < length;) {
    const start = i,
      key = flags[i];
    while (i < length && flags[i] === key) i++;
    counts[key] += i - start;
    colors.push(groups[key][2] + " " + (100 * start) / length + "% " + (100 * i) / length + "%");
  }
  lane.style.background = "linear-gradient(to right," + colors.join(",") + ")";
  groups.forEach(([, label, color], i) => {
    if (!counts[i]) return;
    const part = document.createElement("span");
    part.style.setProperty("--ink", color);
    part.textContent = label + " " + counts[i];
    legend.append(part);
  });
  return flags;
}

function paint(canvas, sample, center, width, dots) {
  const { image, item } = sample;
  const ctx = canvas.getContext("2d");
  const scale =
    width && center
      ? canvas.width / width
      : Math.min(canvas.width / image.width, canvas.height / image.height);
  const x = canvas.width / 2 - (width && center ? center.x + 0.5 : image.width / 2) * scale;
  const y = canvas.height / 2 - (width && center ? center.y + 0.5 : image.height / 2) * scale;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.drawImage(image, x, y, image.width * scale, image.height * scale);
  if (dots)
    for (const p of item.gt.points) {
      if (!p.visible) continue;
      ctx.beginPath();
      ctx.arc(x + (p.x + 0.5) * scale, y + (p.y + 0.5) * scale, 16, 0, 2 * Math.PI);
      ctx.strokeStyle = "#152632";
      ctx.lineWidth = 5;
      ctx.stroke();
      ctx.strokeStyle = pointKinds[p.state]?.color || "#fff";
      ctx.lineWidth = 3;
      ctx.stroke();
    }
}

export class Inspection {
  constructor(state, seek, visit, api) {
    this.state = state;
    this.seek = seek;
    this.marks = new Marks(visit);
    this.gallery = new Gallery(seek, api);
    document.body.classList.add("ball-review");
    $("datasets-label").textContent = "データセット";
    $("clips-label").textContent = "クリップ";
    $("layers-label").textContent = "表示";
    $("scene-search").placeholder = "動画名・クリップ ID を検索";
    $("frame-position").before($("frame-jump"));
    $("timeline-detail").append($("play-intervals"));
    for (const id of ["marks-open", "replay", "clip-nav", "prev-run", "next-run", "reset-search"])
      $(id).hidden = false;
    $("quality-track").onclick = (e) => {
      const rect = e.currentTarget.getBoundingClientRect();
      seek(Math.floor(((e.clientX - rect.left) / rect.width) * state.total));
    };
    $("frame-index").oninput = () => { this.editing = true; };
    $("frame-index").onblur = () => { this.editing = false; };
    $("frame-index").onchange = (e) => {
      this.editing = false;
      if (Number.isInteger(e.target.valueAsNumber)) seek(e.target.valueAsNumber);
      else e.target.value = state.frame;
    };
    $("crop-dots").onchange = $("crop-size").onchange = () => this.strip();
    $("prev-run").onclick = () => this.run(-1);
    $("next-run").onclick = () => this.run(1);
    document.addEventListener("keydown", (e) => {
      if (
        !this.ready ||
        e.altKey ||
        e.ctrlKey ||
        e.metaKey ||
        e.isComposing ||
        document.querySelector("dialog[open]") ||
        e.target.closest("input,select,textarea,.play-cell,.play-track,[contenteditable]")
      )
        return;
      const key = e.key.toLowerCase();
      if (key === " " && e.target.closest("button,summary")) return;
      const actions = {
        arrowleft: "previous",
        arrowright: "next",
        " ": "play",
        "[": "prev-run",
        "]": "next-run",
        j: "next-clip",
        k: "prev-clip",
        g: "show-gt",
        r: "replay",
      };
      const action = actions[key]
        ? $(actions[key])
        : !state.playing && !state.scrub && this.marks.buttons[Number(key) - 1];
      if (action) {
        e.preventDefault();
        if (!e.repeat || key.startsWith("arrow")) action.click();
      }
    });
    this.clear();
  }
  clear() {
    this.ready = false;
    this.editing = false;
    this.current = null;
    this.gallery.cancel();
    this.serial = (this.serial || 0) + 1;
    this.marks.clear();
    for (const id of ["inspect", "frame-jump", "timeline-detail", "clip-issues", "source-note"])
      $(id).hidden = true;
    $("filmstrip").replaceChildren();
  }
  bind(scene, review) {
    this.flags = track(review);
    this.marks.bind(scene, review);
    this.gallery.bind(scene, review);
    $("frame-index").max = String(scene.frames - 1);
    $("clip-issues").hidden = !review.issues?.length;
    $("clip-issues")
      .querySelector("ul")
      .replaceChildren(
        ...(review.issues || []).map((text) => {
          const li = document.createElement("li");
          li.textContent = text;
          return li;
        }),
      );
    $("timeline-detail").hidden = !this.state.catalog.play_intervals_available;
    $("replay").disabled = scene.frames < 2;
    const filter = $("review-state-filter").value;
    const preferred = [filter, "short_gap", "unresolved", "interpolated", "observed"].find(
      (k) => review.positions[k]?.length,
    );
    if (preferred) $("review-jump-state").value = preferred;
  }
  run(direction) {
    const positions = this.state.review?.positions[$("review-jump-state").value] || [];
    const starts = positions.filter((f, i) => !i || positions[i - 1] !== f - 1);
    const frame = jumpTarget(starts, this.state.frame, direction);
    if (frame !== null) this.seek(frame);
  }
  present(item) {
    this.ready = true;
    $("inspect").hidden = $("frame-jump").hidden = false;
    if (!this.editing) $("frame-index").value = String(item.index);
    $("quality-track").querySelector("i").style.left =
      (100 * (item.index + 0.5)) / this.state.total + "%";
    $("quality-track").setAttribute("aria-valuenow", String(item.index));
    if (this.state.review.source === "latte_mv") {
      if (item.gt.points.length) {
        $("frame-supervision").textContent = "擬似ラベル";
        $("frame-review-reason").textContent =
          "自動推定位置です。学習での採用には明示的な指定が必要です。";
      }
      $("scene-review-meta").textContent =
        "LATTE-MV · " + this.state.review.split + " · 自動推定の擬似ラベル";
    }
    $("source-note").textContent = item.review.note || "";
    $("source-note").hidden = !item.review.note;
    this.current = item;
    this.strip();
  }
  async strip() {
    if (!this.ready) return;
    const token = ++this.serial;
    const { frame, buffer, total, playing } = this.state;
    const host = $("filmstrip");
    const moving = playing || this.state.scrub;
    if (!moving) this.marks.display(this.current);
    host.style.visibility = moving ? "hidden" : "";
    if (moving) {
      $("crop-info").textContent = playing ? "一時停止で比較" : "移動中…";
      return;
    }
    $("crop-info").textContent = "読み込み中…";
    host.replaceChildren();
    let start = frame - 2;
    // Keep both bounding observations on screen throughout a 1–3 frame gap.
    const gaps = this.state.review.positions.short_gap;
    if (gaps.includes(frame)) {
      let first = frame,
        last = frame;
      while (gaps.includes(first - 1)) first--;
      while (gaps.includes(last + 1)) last++;
      start = Math.min(first - 1, Math.max(start, last - 3));
    }
    start = Math.max(0, Math.min(total - 5, start));
    const frames = Array.from({ length: Math.min(total, 5) }, (_, i) => start + i);
    try {
      const samples = await Promise.all(
        frames.map(async (f) => {
          const [{ preview }, image] = await Promise.all([buffer.meta(f), buffer.image(f)]);
          return { item: preview.items.find((i) => i.index === f), image };
        }),
      );
      if (token !== this.serial || buffer.disposed || this.state.frame !== frame) return;
      // A neighbouring point is only a crop anchor, never a new position label.
      const nearby = [...samples].sort(
        (a, b) => Math.abs(a.item.index - frame) - Math.abs(b.item.index - frame),
      );
      const anchor = nearby.find(({ item }) => item.gt.points.length === 1 && item.gt.points[0].visible);
      let width = Number($("crop-size").value);
      let center = anchor?.item.gt.points[0];
      let caption = width && center ? "中心 f" + anchor.item.index : "全体";
      if (width === -1 && center) {
        // Fit the union of visible positions, including the far side of a gap.
        const points = samples.flatMap((s) => s.item.gt.points.filter((p) => p.visible));
        const xs = points.map((p) => p.x),
          ys = points.map((p) => p.y);
        const x0 = Math.min(...xs),
          x1 = Math.max(...xs);
        const y0 = Math.min(...ys),
          y1 = Math.max(...ys);
        center = { x: (x0 + x1) / 2, y: (y0 + y1) / 2 };
        width = Math.ceil(Math.max(112, x1 - x0 + 44, ((y1 - y0 + 32) * 16) / 9));
        caption = "幅 " + width + " px";
        if (width >= samples[0].image.width) {
          width = 0;
          caption = "全体";
        }
      }
      $("crop-info").textContent = caption;
      for (const sample of samples) {
        const f = sample.item.index;
        const tile = document.createElement("button");
        tile.setAttribute("aria-current", String(f === frame));
        tile.onclick = () => this.seek(f);
        const canvas = document.createElement("canvas");
        canvas.width = 320;
        canvas.height = 180;
        paint(canvas, sample, center, width, $("crop-dots").checked);
        tile.append(canvas, "f" + f + " " + groups[this.flags[f]][1]);
        host.append(tile);
      }
    } catch (error) {
      if (token === this.serial)
        $("crop-info").textContent = "比較画像を取得できません。 " + error.message;
    }
  }
}

// At most three full JPEGs in flight; retain only cropped canvases for this page.
class Gallery {
  constructor(seek, api) {
    this.seek = seek;
    this.api = api;
    this.dialog = $("gallery");
    this.dialog.onclose = () => this.cancel();
    $("gallery-close").onclick = () => this.dialog.close();
    $("gallery-open").onclick = () => {
      if (!this.dialog.open) this.dialog.showModal();
      this.show(0);
    };
    $("gallery-order").onchange = () => this.show(0);
    $("gallery-rings").onchange = () =>
      this.dialog.classList.toggle("hide-rings", !$("gallery-rings").checked);
    $("gallery-prev").onclick = () => this.show(this.page - 1);
    $("gallery-next").onclick = () => this.show(this.page + 1);
  }
  cancel() {
    this.request?.abort();
    $("gallery-grid").replaceChildren();
  }
  bind(scene, review) {
    this.scene = scene;
    this.digest = review.digest;
    const exclude = new Set([...review.positions.context, ...review.positions.multiple]);
    this.frames = review.positions.observed.filter((i) => !exclude.has(i));
    $("gallery-open").disabled = !this.frames.length;
    $("gallery-open").textContent = review.source === "latte_mv" ? "擬似ラベル一覧" : "観測点一覧";
  }
  show(page) {
    this.cancel();
    this.request = new AbortController();
    const { signal } = this.request;
    this.page = page;
    const sample = $("gallery-order").value === "sample";
    const size = 12,
      count = this.frames.length;
    const selected =
      sample && count > size
        ? Array.from({ length: size }, (_, i) => this.frames[Math.floor(((i + 0.5) * count) / size)])
        : this.frames.slice(page * size, (page + 1) * size);
    $("gallery-title").textContent = $("gallery-open").textContent;
    $("gallery-info").textContent = "対象区間・単一球　" + count + " コマ";
    $("gallery-prev").disabled = sample || page === 0;
    $("gallery-next").disabled = sample || (page + 1) * size >= count;
    const tasks = selected.map((frame) => {
      const tile = document.createElement("button");
      tile.disabled = true;
      tile.textContent = "f" + frame;
      tile.onclick = () => {
        this.dialog.close();
        this.seek(frame);
      };
      $("gallery-grid").append(tile);
      return { tile, frame };
    });
    let completed = 0,
      failed = 0;
    const progress = () => {
      $("gallery-status").textContent =
        `${completed} / ${selected.length} 件を読込　` +
        (failed
          ? `${failed} 件を表示できません。各コマのエラーを確認してください。`
          : "画像を選ぶと、そのコマへ移動します。");
    };
    progress();
    const worker = async () => {
      while (!signal.aborted && tasks.length) {
        const { tile, frame } = tasks.shift();
        const params = new URLSearchParams({ scene: this.scene.id });
        let image;
        try {
          const result = await this.api("/api/preview?" + params + "&start=" + frame, { signal });
          if (result.digest !== this.digest) throw new Error("注釈の版が変わりました");
          const item = result.items[0];
          const point = item.gt.points[0];
          if (
            item.index !== frame ||
            item.gt.points.length !== 1 ||
            point?.state !== "observed" ||
            !point.visible
          )
            throw new Error("観測点が一致しません");
          image = await loadBitmap("/api/image?" + params + "&frame=" + frame, signal);
          if (signal.aborted) return;
          const canvas = document.createElement("canvas");
          canvas.width = 320;
          canvas.height = 180;
          paint(canvas, { item, image }, point, 112, false);
          const area = document.createElement("span");
          area.append(canvas);
          tile.prepend(area);
          tile.disabled = false;
        } catch (error) {
          if (signal.aborted) return;
          tile.append("　" + error.message);
          failed++;
        } finally {
          image?.close();
        }
        completed++;
        progress();
      }
    };
    for (let i = 0; i < 3; i++) worker();
  }
}
