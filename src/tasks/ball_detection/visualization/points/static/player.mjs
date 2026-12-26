import { FrameBuffer, SequentialClock } from "/shared/playback.mjs";
import { icon } from "/shared/icons.mjs";
import { clamp } from "./time.mjs";

export function imageUrl(key, frame) {
  return "/api/image?" + new URLSearchParams({ scene: key, frame });
}

export class Player {
  constructor($, onFrame, mark, notify, onSeek) {
    this.$ = $;
    this.onFrame = onFrame;
    this.onSeek = onSeek;
    this.notify = notify;
    this.epoch = 0;
    this.serial = 0;
    this.speed = 1;
    this.show = true;
    this.canvas = $("screen");
    this.ctx = this.canvas.getContext("2d");
    const pos = (e) => {
      const r = this.canvas.getBoundingClientRect();
      return [(e.clientX - r.left) / r.width, (e.clientY - r.top) / r.height];
    };
    this.canvas.onpointermove = (e) => {
      if (this.image && !this.playing && this.aim) this.magnify(...pos(e));
    };
    this.canvas.onpointerleave = () => ($("loupe").hidden = true);
    this.canvas.onclick = (e) => {
      if (!this.image) return;
      if (!this.aim || this.playing) {
        this.toggle();
        return;
      }
      if (this.f !== this.displayed) return;
      const [x, y] = pos(e);
      mark({
        kind: "observed",
        x: x * this.axis.size[0],
        y: y * this.axis.size[1],
      });
    };
    $("mark").onclick = () => {
      this.show = !this.show;
      $("mark").setAttribute("aria-pressed", this.show);
      this.draw();
    };
    $("play").onclick = () => this.toggle();
    $("speed").onchange = () => {
      this.speed = Number($("speed").value);
      this.clock = null;
    };
  }
  reset() {
    this.pause();
    this.serial++;
    this.buffer?.dispose();
    this.buffer = null;
    this.image = null;
    this.displayed = null;
    this.f = null;
    this.canvas.width = 0;
    this.$("empty").hidden = false;
    this.$("loading").hidden = true;
    this.$("empty").textContent = "映像と元の時刻を照合しています…";
    this.$("zone").textContent = "";
  }
  async open(key, axis, f) {
    this.axis = axis;
    // Metadata is already in the local timeline. Use the shared bounded JPEG cache
    // and map local cache indices to the recording's frame numbers at the edge.
    this.buffer = new FrameBuffer({
      scene: key,
      total: axis.hi - axis.lo + 1,
      json: async (url) => {
        const q = new URL(url, location.href).searchParams;
        return {
          items: Array.from({ length: Number(q.get("count")) }, (_, j) => ({
            index: Number(q.get("start")) + j,
          })),
        };
      },
      bitmap: async (url, signal) => {
        const j = Number(new URL(url, location.href).searchParams.get("frame"));
        const response = await fetch(imageUrl(key, j + axis.lo), { signal });
        if (!response.ok)
          throw Error("映像を読み込めませんでした。元動画を確認してください。");
        return createImageBitmap(await response.blob());
      },
    });
    await this.seek(f);
  }
  get ready() {
    return this.image && this.f === this.displayed;
  }
  scrubbing(frame) {
    this.pause();
    // Keep the thumb at the most recent pointer position even when a
    // previous HTTP request finishes between two throttled previews.
    if (frame !== this.f) {
      this.serial++;
      clearTimeout(this.signal);
    }
  }
  async seek(frame, play = false) {
    if (!this.buffer) return;
    if (!play) {
      this.pause();
      this.onSeek(clamp(Math.round(frame), this.axis.lo, this.axis.hi));
    }
    const axis = this.axis,
      f = clamp(Math.round(frame), axis.lo, axis.hi);
    if (!play && this.ready && this.displayed === f) {
      this.$("loading").hidden = true;
      this.onFrame(f);
      this.draw();
      return;
    }
    this.f = f;
    const ticket = ++this.serial;
    this.$("loupe").hidden = true;
    clearTimeout(this.signal);
    this.signal = setTimeout(() => {
      if (this.serial === ticket) this.$("loading").hidden = false;
    }, 180);
    try {
      const result = await this.buffer.get(f - axis.lo, { seek: !play });
      if (ticket !== this.serial) return;
      this.buffer.pin(f - axis.lo, { playing: play });
      this.image = result.image;
      this.displayed = f;
      this.canvas.dataset.frame = f;
      this.$("empty").hidden = true;
      this.onFrame(f);
      this.draw();
      // A stopped seek needs only the requested image. Dense prefetch is
      // reserved for playback, where every sequential frame is consumed.
    } catch (error) {
      if (ticket !== this.serial || error.name === "AbortError") return;
      this.pause();
      this.notify(error.message, true);
      this.$("empty").hidden = false;
      this.$("empty").textContent = error.message;
      this.image = null;
      this.canvas.width = 0;
    } finally {
      if (ticket === this.serial) {
        clearTimeout(this.signal);
        this.$("loading").hidden = true;
      }
    }
  }
  pause() {
    this.epoch++;
    this.playing = false;
    this.clock = null;
    this.range = null;
    this.$("strip").hidden = false;
    this.$("play").innerHTML = icon("play");
    cancelAnimationFrame(this.tick);
    this.onPause?.();
  }
  toggle() {
    if (this.playing) this.pause();
    else this.play();
  }
  async play(range = null) {
    if (!this.buffer) return;
    this.pause();
    const epoch = this.epoch;
    const [first, last] = range || [this.axis.lo, this.axis.hi];
    this.playing = true;
    this.range = range;
    this.$("play").innerHTML = icon("pause");
    if (range || this.f >= last) await this.seek(first, true);
    const step = async (now) => {
      if (!this.playing || this.epoch !== epoch) return;
      if (!this.clock)
        this.clock = new SequentialClock(this.axis.fps * this.speed, now);
      if (this.clock.due(now)) {
        if (
          this.f >= last &&
          (!range || this.$("repeat").getAttribute("aria-pressed") !== "true")
        ) {
          this.pause();
          return;
        }
        this.clock.commit(now);
        await this.seek(this.f >= last ? first : this.f + 1, true);
      }
      if (this.playing && this.epoch === epoch)
        this.tick = requestAnimationFrame(step);
    };
    if (this.playing && this.epoch === epoch)
      this.tick = requestAnimationFrame(step);
  }
  setAim(on) {
    this.aim = on;
    this.canvas.classList.toggle("aim", on);
    this.$("loupe").hidden = true;
  }
  draw() {
    const image = this.image;
    if (!image) return;
    const { width: w, height: h } = image;
    if (this.canvas.width !== w || this.canvas.height !== h) {
      this.canvas.width = w;
      this.canvas.height = h;
    }
    this.ctx.drawImage(image, 0, 0);
    if (!this.show) return;
    const radius = clamp(
      (17 * w) / Math.max(1, this.canvas.clientWidth),
      16,
      50,
    );
    for (const [, xy] of this.positions || []) {
      if (!xy) continue;
      const x = (xy[0] / this.axis.size[0]) * w,
        y = (xy[1] / this.axis.size[1]) * h;
      const c = this.ctx;
      c.beginPath();
      c.arc(x, y, radius, 0, Math.PI * 2);
      for (const [color, line] of [
        ["#041019ef", 0.34],
        ["#dfff36", 0.18],
      ]) {
        c.strokeStyle = color;
        c.lineWidth = radius * line;
        c.stroke();
      }
      c.beginPath();
      for (const [i, j] of [
        [0, 1],
        [0, -1],
        [1, 0],
        [-1, 0],
      ]) {
        c.moveTo(x + radius * 0.6 * i, y + radius * 0.6 * j);
        c.lineTo(x + radius * 1.26 * i, y + radius * 1.26 * j);
      }
      c.strokeStyle = "#fff";
      c.lineWidth = 2;
      c.stroke();
    }
  }
  magnify(u, v) {
    const lens = this.$("loupe"),
      ctx = lens.getContext("2d"),
      el = this.canvas;
    lens.hidden = false;
    lens.style.left =
      clamp(
        el.offsetLeft + el.offsetWidth * u + (u > 0.6 ? -183 : 25),
        0,
        this.$("stage").clientWidth - 160,
      ) + "px";
    lens.style.top =
      clamp(
        el.offsetTop + el.offsetHeight * v - 80,
        0,
        this.$("stage").clientHeight - 160,
      ) + "px";
    ctx.fillStyle = "#151b24";
    ctx.fillRect(0, 0, 184, 184);
    ctx.drawImage(
      this.image,
      u * el.width - 23,
      v * el.height - 23,
      46,
      46,
      0,
      0,
      184,
      184,
    );
    ctx.beginPath();
    for (const [x, y] of [
      [1, 0],
      [0, 1],
      [-1, 0],
      [0, -1],
    ]) {
      ctx.moveTo(92 + x * 7, 92 + y * 7);
      ctx.lineTo(92 + x * 50, 92 + y * 50);
    }
    ctx.strokeStyle = "black";
    ctx.lineWidth = 4;
    ctx.stroke();
    ctx.strokeStyle = "#bcff59";
    ctx.lineWidth = 2;
    ctx.stroke();
  }
}
