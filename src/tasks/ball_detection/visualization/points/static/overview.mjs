import { clock, clamp, complete } from "./time.mjs";

// This ruler always spans the original movie, regardless of detail zoom.
export class Overview {
  constructor(el, actions) {
    this.el = el;
    this.actions = actions;
    const frame = (e) => {
      const box = el.getBoundingClientRect();
      return clamp(
        Math.floor(((e.clientX - box.left) / box.width) * (this.axis.hi + 1)),
        0,
        this.axis.hi,
      );
    };
    let dragging = false;
    el.onpointerdown = (e) => {
      if (!this.axis?.source || e.target.closest("button")) return;
      e.preventDefault();
      el.setPointerCapture(e.pointerId);
      dragging = true;
      actions.scrub(frame(e), "seek", false);
    };
    el.onpointermove = (e) => {
      if (!this.axis?.source) return;
      const f = frame(e);
      if (dragging) actions.scrub(f, "seek", false);
      else if (!e.target.closest("button"))
        el.title = clock(this.axis.time(f)) + " · f" + f;
    };
    el.onpointerup = (e) => {
      if (dragging) actions.scrub(frame(e), "seek", true);
      dragging = false;
    };
    el.onpointercancel = () => {
      dragging = false;
      actions.cancel();
    };
  }
  render(session) {
    const a = session.axis;
    this.axis = a;
    const track = document.getElementById("overviewTrack");
    document.getElementById("axisTitle").textContent = a.source
      ? "元動画"
      : "保存分";
    this.el.classList.toggle("offline", !a.source);
    const count = a.windows.length;
    track.replaceChildren(
      ...a.windows.map(([key, l, r], i) => {
        const b = document.createElement("button");
        b.textContent = i + 1;
        b.title =
          "クリップ " +
          (i + 1) +
          (a.source ? "　" + clock(a.time(l)) + " – " + clock(a.time(r)) : "");
        b.setAttribute("aria-label", b.title);
        b.setAttribute("aria-pressed", String(key === a.key));
        b.className = "slot";
        const status =
          key === session.key
            ? session.check.status
            : a.doc.checks[key]?.status;
        b.dataset.status = status || "unseen";
        b.style.left =
          (a.source ? (100 * l) / (a.hi + 1) : (i * 100) / count) + "%";
        b.style.width =
          (a.source ? (100 * (r - l + 1)) / (a.hi + 1) : 100 / count) + "%";
        b.onclick = () => this.actions.pick(key);
        return b;
      }),
    );
    document.getElementById("overviewPoints").replaceChildren(
      ...session.points.filter(complete).map((p) => {
        const segment = document.createElement("span");
        segment.style.left = (100 * p.start) / (a.hi + 1) + "%";
        segment.style.width = (100 * (p.end - p.start + 1)) / (a.hi + 1) + "%";
        segment.className = p.phase;
        return segment;
      }),
    );
  }
  paint(a, f) {
    if (!a.source) return;
    const width = a.hi + 1;
    const box = document.getElementById("viewport");
    box.style.left = (100 * a.left) / width + "%";
    box.style.width = (100 * (a.right - a.left + 1)) / width + "%";
    document.getElementById("needle").style.left =
      (100 * (f + 0.5)) / width + "%";
  }
}
