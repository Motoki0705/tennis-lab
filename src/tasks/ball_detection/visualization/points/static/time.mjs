export const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
export const complete = (p) => p?.start != null && p.end != null;
export const inside = (p, f) => complete(p) && p.start <= f && f <= p.end;
export function clock(seconds) {
  const t = Math.round(seconds * 1000);
  return (
    String(Math.floor(t / 60000)).padStart(2, "0") +
    ":" +
    String(Math.floor(t / 1000) % 60).padStart(2, "0") +
    "." +
    String(t % 1000).padStart(3, "0")
  );
}

export function runs(begin, end, read) {
  const output = [];
  let start = begin,
    value = read(begin);
  for (let i = begin + 1; i <= end + 1; i++) {
    const v = i > end ? null : read(i);
    if (value !== v) {
      if (value != null) output.push([start, i - 1, value]);
      start = i;
      value = v;
    }
  }
  return output;
}

function distance([, l, r], f) {
  return Math.max(l - f, f - r, 0);
}

export class Axis {
  constructor(data) {
    Object.assign(this, data);
    this.lo = this.source ? 0 : this.first;
    this.hi = this.pts.length ? this.lo + this.pts.length - 1 : this.last;
    const [n, d = 1] = this.time_base.split("/").map(Number);
    this.unit = n / d;
    this.labels = new Map(
      data.rows.map(([f, usable, target, balls]) => [
        f,
        { usable, target, balls },
      ]),
    );
    this.windows = [
      ...(data.windows || [["", data.first, data.last, ...data.target]]),
    ].sort((x, y) => x[1] - y[1]);
    this.useWindow(
      data.key || this.windows.find((w) => w[1] === data.first)?.[0],
    );
  }
  useWindow(key) {
    const slot = this.windows.find((w) => w[0] === key);
    if (!slot) throw Error("元動画の区間が見つかりません");
    const [, first, last, start = first, end = last] = slot;
    this.key = key;
    this.first = first;
    this.last = last;
    this.target = [start, end];
    this.candidates = runs(start, end, (f) =>
      this.labels.get(f)?.balls.length ? true : null,
    );
    this.fit();
    if (this.source) {
      this.left = this.move(this.first, -4);
      this.right = this.move(this.last, 4);
    }
  }
  nearest(frame) {
    return this.windows.reduce((best, w) =>
      distance(w, frame) < distance(best, frame) ? w : best,
    );
  }
  nextWindow(end, checks) {
    const pos = this.windows.findIndex((w) => w[0] === this.key);
    return this.windows
      .slice(pos + 1)
      .find(
        ([key, , last]) =>
          last > end && !["held", "done"].includes(checks[key]?.status),
      );
  }
  fit() {
    this.left = this.first;
    this.right = this.last;
  }
  time(f) {
    if (!this.pts.length) return 0;
    return (
      (this.pts[clamp(f, this.lo, this.hi) - this.lo] - this.pts[0]) * this.unit
    );
  }
  move(f, seconds, side = 0) {
    const target = this.time(f) + seconds;
    let a = this.lo,
      b = this.hi;
    while (a < b) {
      const mid = Math.floor((a + b) / 2);
      if (this.time(mid) < target - 1e-8) a = mid + 1;
      else b = mid;
    }
    if (a === this.lo || side === 1) return a;
    if (side === -1) return this.time(a) > target + 1e-8 ? a - 1 : a;
    return target - this.time(a - 1) < this.time(a) - target ? a - 1 : a;
  }
  extent(p) {
    return [this.move(p.start, -p.before, 1), this.move(p.end, p.after, -1)];
  }
  zoom(factor, anchor) {
    const len = this.right - this.left;
    const width = clamp(
      Math.round(len * factor),
      Math.min(this.hi - this.lo, 14),
      this.hi - this.lo,
    );
    this.left = clamp(
      Math.round(anchor - (width * (anchor - this.left)) / Math.max(1, len)),
      this.lo,
      this.hi - width,
    );
    this.right = this.left + width;
  }
  reveal(f) {
    if (f < this.left || f > this.right) {
      const width = this.right - this.left;
      this.left = clamp(f - Math.floor(width * 0.33), this.lo, this.hi - width);
      this.right = this.left + width;
    }
  }
  missing(p) {
    const frames = [];
    if (complete(p))
      for (let f = p.start; f <= p.end; f++)
        if (!p.marks[f] && !this.labels.get(f)?.usable) frames.push(f);
    return frames;
  }
}

export class Timeline {
  constructor(canvas, tip, actions) {
    this.el = canvas;
    this.tip = tip;
    const pos = (e) => {
      const box = canvas.getBoundingClientRect();
      const a = actions.axis();
      if (!a) return;
      return clamp(
        Math.floor(
          a.left +
            ((e.clientX - box.left) / box.width) * (a.right - a.left + 1),
        ),
        a.left,
        a.right,
      );
    };
    canvas.onwheel = (e) => {
      if (actions.axis()) {
        e.preventDefault();
        actions.zoom(e.deltaY < 0 ? 0.7 : 1.4, pos(e));
      }
    };
    let drag = null;
    canvas.onpointerdown = (e) => {
      if (!actions.axis()) return;
      const p = actions.active(),
        f = pos(e),
        a = actions.axis();
      drag = "seek";
      if (p?.phase === "draft" && e.offsetY > canvas.clientHeight * 0.7) {
        for (const k of ["start", "end"])
          if (
            p[k] != null &&
            Math.abs(f - p[k]) *
              (canvas.clientWidth / (a.right - a.left + 1)) <=
              9
          )
            drag = k;
      }
      if (e.isTrusted) canvas.setPointerCapture(e.pointerId);
      actions.scrub(f, drag, false);
    };
    canvas.onpointermove = (e) => {
      const a = actions.axis();
      if (!a) return;
      const f = pos(e);
      tip.hidden = false;
      tip.textContent = clock(a.time(f)) + " · f" + f;
      tip.style.left =
        clamp(e.offsetX, 0, Math.max(0, canvas.clientWidth - 80)) + "px";
      if (drag) actions.scrub(f, drag, false);
    };
    canvas.onpointerup = (e) => {
      if (drag) actions.scrub(pos(e), drag, true);
      drag = null;
    };
    canvas.onpointercancel = () => {
      drag = null;
      actions.cancel();
    };
    canvas.onpointerleave = () => (tip.hidden = true);
    new ResizeObserver(() => actions.redraw()).observe(canvas);
  }
  draw(a, f, points, current) {
    const el = this.el,
      w = el.clientWidth,
      h = el.clientHeight,
      dpr = window.devicePixelRatio || 1;
    if (!a || !w) return;
    if (el.width !== Math.round(w * dpr) || el.height !== Math.round(h * dpr)) {
      el.width = Math.round(w * dpr);
      el.height = Math.round(h * dpr);
    }
    const c = el.getContext("2d"),
      len = a.right - a.left + 1,
      dx = w / len;
    c.setTransform(dpr, 0, 0, dpr, 0, 0);
    c.clearRect(0, 0, w, h);
    const x = (n) => (n - a.left) * dx,
      step = (h - 24) / 3,
      y = (i) => 21 + (i + 0.5) * step;
    function rect(l, r, row, col, ht = 11) {
      if (r < a.left || l > a.right) return;
      c.fillStyle = col;
      c.fillRect(
        x(l),
        Math.round(y(row) - ht / 2),
        Math.max(1, (r - l + 1) * dx),
        ht,
      );
    }
    c.font = "11px monospace";
    for (let i = 0; i < 3; i++)
      rect(a.left, a.right, i, "#2a3546", i === 2 ? 16 : 11);
    const jump = Math.max(1, Math.ceil(len / Math.max(1, Math.floor(w / 95))));
    for (let j = a.left; j <= a.right; j += jump) {
      c.fillStyle = "#9eafc1";
      c.fillText(
        len < 130 ? "f" + j : clock(a.time(j)).slice(0, -2),
        x(j) + 2,
        13,
      );
      c.fillStyle = "#9eaabe28";
      c.fillRect(x(j), 18, 1, h - 18);
    }
    for (const [, l, r] of a.windows)
      rect(l, r, 0, l === a.first ? "#80aafa" : "#4a6590");
    rect(...a.target, 0, "#b4d2ff", 4);
    if (
      this.labelsFor !== a.labels ||
      this.labelLeft !== a.left ||
      this.labelRight !== a.right ||
      this.marked !== current ||
      this.marks !== current?.marks ||
      this.start !== current?.start ||
      this.end !== current?.end
    ) {
      this.labelsFor = a.labels;
      this.labelLeft = a.left;
      this.labelRight = a.right;
      this.marked = current;
      this.marks = current?.marks;
      this.start = current?.start;
      this.end = current?.end;
      this.segments = runs(a.left, a.right, (j) => {
        const row = a.labels.get(j);
        if (current?.marks[j]) return "#96ecfa";
        if (row?.usable) return row.balls.length ? "#55deb5" : "#37645e";
        return row || inside(current, j) ? "#ffbc60" : null;
      });
    }
    for (const [l, r, col] of this.segments) rect(l, r, 1, col);
    for (const p of points) {
      if (complete(p)) {
        if (p === current) rect(...a.extent(p), 2, "#77859f", 14);
        rect(
          p.start,
          p.end,
          2,
          p === current
            ? "#3c977f"
            : p.phase === "confirmed"
              ? "#246d61"
              : "#586372",
          14,
        );
      }
    }
    if (current)
      for (const k of ["start", "end"]) {
        const n = current[k];
        if (n == null) continue;
        const xx = clamp(x(n + 0.5), 2, w - 2);
        if (n < a.left || n > a.right) continue;
        c.fillStyle = k === "start" ? "#5ffbd1" : "#ffb35c";
        c.fillRect(xx - 3, y(2) - 10, 6, 20);
      }
    if (f < a.left || f > a.right) return;
    const xx = clamp(x(f + 0.5), 1, w - 1);
    c.fillStyle = "#fff";
    c.fillRect(xx - 1, 18, 2, h - 18);
    c.beginPath();
    c.moveTo(xx - 5, 16);
    c.lineTo(xx + 5, 16);
    c.lineTo(xx, 23);
    c.fill();
  }
}
