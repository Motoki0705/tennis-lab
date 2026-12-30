// The page. Its state is one view, one step and one time; ``render`` draws from them.
import { charts } from "./charts.js";
import { $, choices, el, swatch } from "./dom.js";
import { centreOf, courtView, distance, projector, ticks, unpack } from "./scene.js";

const WIDTH = 768, HEIGHT = 448, FPS = 30;
const TRAIL = 8; // times of the ball that stay visible, as in the movies of E035
const JOINTS = 22;
const SHORT = { ball_m: "球", pelvis_m: "骨盤", mpjpe_mm: "MPJPE" };
const NAMES = { main: "描き直しあり", geometry: "Geometry だけ", halfway: "20,000 更新" };
const ROLES = { bad: "悪い", middle: "ふつう", good: "良い" };
const PLAYERS = {
  2: { 0: "手前の選手", 2: "奥の選手" },
  4: { 0: "手前の選手 1", 1: "手前の選手 2", 2: "奥の選手 1", 3: "奥の選手 2" },
};
const SIDES = { corner: ["斜め", 68, 24], top: ["上から", 90, 90], side: ["横から", 90, 0] };
const RAD = Math.PI / 180;

const state = {
  step: 1, frame: 0, playing: false, walking: 0, focus: "all", film: "original",
  shown: { truth: true, main: true }, turn: 68 * RAD, tilt: 24 * RAD,
  view: null, scope: null, // for the charts
};
let data, numbers, view, scene; // the records, the chosen one, and its points
let names, order; // of the generations
let graphs;

const length = (m) => (m < 1 ? `${(m * 100).toFixed(m < 0.1 ? 1 : 0)}\u00a0cm` : `${m.toFixed(2)}\u00a0m`);
const seconds = (frame) => (frame / FPS).toFixed(2);

// ---- colours for the canvases: the variables of the page as the browser resolves them
const probe = document.body.appendChild(el("i", { hidden: true }));
let colours = {};
function colour(name) {
  return (colours[name] ??= ((probe.style.color = `var(--${name})`), getComputedStyle(probe).color));
}

// ---- files of one view
async function points(folder, name) {
  const found = await record(`${folder}/${name}.json`);
  return { ...found, points: unpack(found) };
}

async function movie(folder, name) {
  // As a whole: then every jump in time is immediate, whatever the server can do.
  const answer = await fetch(`${folder}/${name}.mp4`);
  if (!answer.ok) throw new Error(`${name}.mp4: ${answer.status}`);
  return URL.createObjectURL(new Blob([await answer.arrayBuffer()], { type: "video/mp4" }));
}

async function open(chosen) {
  pause();
  view = chosen;
  const folder = `views/${chosen.id}`;
  const mine = { folder, films: {} };
  const parts = [["truth", points], ...order.map((key) => [key, points]), ["film", movie]];
  let done = 0, failed = false;
  const tell = () => {
    if (view === chosen && !failed) $("status").textContent = `読み込み中 ${done} / ${parts.length}`;
  };
  $("stage").classList.add("loading");
  picked();
  tell();
  try {
    await Promise.all(parts.map(async ([name, read]) => {
      const found = await read(folder, name);
      if (name === "film") mine.films.original = found;
      else mine[name] = found;
      done++;
      tell();
    }));
  } catch (error) {
    failed = true; // the other files may still arrive
    if (view !== chosen) return;
    // The picture of the view before must not stand under the name of this one.
    if (scene) release(scene);
    scene = null;
    $("stage").classList.add("failed");
    $("trails").replaceChildren();
    $("status").textContent = `読み込めない: ${error.message}`;
    return;
  }
  if (view !== chosen) {
    release(mine);
    return;
  }
  if (scene) release(scene);
  scene = mine;
  scene.project = projector(chosen.camera);
  scene.centre = centreOf(chosen.camera);
  scene.targets = targets();
  state.frame = Math.max(0, Array.from({ length: chosen.frames }, (_, f) => f).findIndex(complete));
  $("time").max = chosen.frames - 1;
  $("time-marks").style.background = runs(scene.truth.ball);
  $("status").textContent = "";
  $("stage").classList.remove("loading", "failed");
  $("video").dataset.film = "";
  trails();
  film();
  render();
}

const release = (old) => Object.values(old.films).forEach((url) => URL.revokeObjectURL(url));
const complete = (f) => scene.truth.ball[f] === "1" && scene.truth.players.every((p) => p[f] === "1");

function runs(flags) {
  // A line where the ball has a truth.
  const stops = [];
  for (let start = 0; start < flags.length; ) {
    let stop = start;
    while (stop < flags.length && flags[stop] === flags[start]) stop++;
    const tone = flags[start] === "1" ? "var(--soft)" : "transparent";
    stops.push(`${tone} ${(100 * start) / flags.length}% ${(100 * stop) / flags.length}%`);
    start = stop;
  }
  return `linear-gradient(90deg, ${stops.join(", ")})`;
}

// ---- what is drawn: the ball is point 0, then 22 joints of each player
// The registered generation comes last, so that it is on top.
const visible = () => ["truth", ...[...order].reverse()].filter((key) => state.shown[key]);
const at = (key, frame, point, step = state.step) =>
  key === "truth" ? scene.truth.points.get(0, frame, point) : scene[key].points.get(step - 1, frame, point);

function targets() {
  // Where to look: the teacher, and at times without one the nearest time before or after.
  const { frames, slots } = view;
  const groups = { ball: [[0, scene.truth.ball]] };
  slots.forEach((slot, i) =>
    (groups[slot < 2 ? "near" : "far"] ??= []).push([1 + JOINTS * i, scene.truth.players[i]]));
  return Object.fromEntries(Object.entries(groups).map(([name, members]) => {
    const found = Array.from({ length: frames }, (_, f) => {
      const seen = members.filter(([, flags]) => flags[f] === "1").map(([p]) => at("truth", f, p));
      return seen.length ? [0, 1, 2].map((i) => seen.reduce((sum, p) => sum + p[i], 0) / seen.length) : null;
    });
    for (let f = 1; f < frames; f++) found[f] ??= found[f - 1];
    for (let f = frames - 2; f >= 0; f--) found[f] ??= found[f + 1];
    return [name, found];
  }));
}

function fit(canvas) {
  const ratio = window.devicePixelRatio || 1;
  const [w, h] = [canvas.clientWidth, canvas.clientHeight];
  const [bw, bh] = [Math.round(w * ratio), Math.round(h * ratio)];
  if (canvas.width !== bw || canvas.height !== bh) Object.assign(canvas, { width: bw, height: bh });
  const ctx = canvas.getContext("2d");
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  ctx.clearRect(0, 0, w, h);
  ctx.lineJoin = ctx.lineCap = "round";
  return [ctx, w, h];
}

function line(ctx, path, key, width) {
  ctx.strokeStyle = colour("casing");
  ctx.lineWidth = width + (key === "truth" ? 2 : 1.4);
  ctx.stroke(path);
  ctx.strokeStyle = colour(key);
  ctx.lineWidth = width;
  ctx.stroke(path);
}

function path(places) {
  const found = new Path2D();
  let pen = false;
  for (const p of places) {
    if (p) found[pen ? "lineTo" : "moveTo"](p[0], p[1]);
    pen = Boolean(p);
  }
  return found;
}

function actors(ctx, place, width, ground) {
  const f = state.frame;
  for (const key of visible()) {
    scene.truth.players.forEach((flags, i) => {
      if (flags[f] !== "1") return;
      const joints = Array.from({ length: JOINTS }, (_, j) => place(at(key, f, 1 + JOINTS * i + j)));
      const bones = new Path2D();
      for (const [a, b] of data.skeleton)
        if (joints[a] && joints[b]) {
          bones.moveTo(...joints[a]);
          bones.lineTo(...joints[b]);
        }
      line(ctx, bones, key, width);
    });
  }
  for (const key of visible()) {
    const places = [];
    for (let i = Math.max(0, f - TRAIL + 1); i <= f; i++)
      places.push(scene.truth.ball[i] === "1" ? place(at(key, i, 0)) : null);
    const ball = places.at(-1);
    if (ball && ground) {
      const [x, y] = at(key, f, 0);
      ctx.strokeStyle = colour(key === "truth" ? "soft" : key);
      ctx.lineWidth = 1;
      ctx.stroke(path([ball, place([x, y, 0])]));
    }
    line(ctx, path(places), key, width * 0.8);
    if (ball) {
      const ring = new Path2D();
      ring.arc(ball[0], ball[1], width * 2.4, 0, 7);
      line(ctx, ring, key, width);
    }
  }
}

function drawFilm() {
  const [ctx, w, h] = fit($("overlay"));
  const zoom = { all: 1, near: 2.2, far: 4, ball: 4 }[state.focus];
  let [left, top] = [0, 0];
  if (zoom > 1) {
    const [u, v] = scene.project(...scene.targets[state.focus][state.frame]);
    const inside = (x, size) => Math.min(0, Math.max(size - size * zoom, size / 2 - x * size * zoom));
    [left, top] = [inside((u + 0.5) / WIDTH, w), inside((v + 0.5) / HEIGHT, h)];
  }
  $("video").style.transform = `translate(${left}px, ${top}px) scale(${zoom})`;
  const place = (p) => {
    const [u, v, front] = scene.project(...p);
    return front && [left + ((u + 0.5) / WIDTH) * w * zoom, top + ((v + 0.5) / HEIGHT) * h * zoom];
  };
  actors(ctx, place, Math.max(1.3, (w / WIDTH) * 2) * (zoom > 1 ? 1.35 : 1), false);
}

const CORNERS = [-8.5, 8.5].flatMap((x) => [-15.5, 15.5].flatMap((y) => [0, 3.4].map((z) => [x, y, z])));
const LINES = [[-5.485, -11.885], [5.485, -11.885], [5.485, 11.885], [-5.485, 11.885]];

function drawCourt() {
  const [ctx, w, h] = fit($("court"));
  const turned = courtView(state.turn, state.tilt);
  const all = CORNERS.map(turned);
  const [low, high] = [Math.min, Math.max].map((end) => [0, 1].map((i) => end(...all.map((p) => p[i]))));
  let scale = Math.min(w / (high[0] - low[0]), h / (high[1] - low[1]));
  let middle = [0, 1].map((i) => (low[i] + high[i]) / 2);
  if (state.focus !== "all") {
    scale *= state.focus === "ball" ? 4 : 5;
    middle = turned(scene.targets[state.focus][state.frame]);
  }
  const place = (p) => {
    const [x, y] = turned(p);
    return [w / 2 + (x - middle[0]) * scale, h / 2 - (y - middle[1]) * scale];
  };
  const ground = path(LINES.map(([x, y]) => place([x, y, 0])));
  ctx.fillStyle = colour("ground");
  ctx.fill(ground);
  ctx.strokeStyle = colour("lines");
  ctx.lineWidth = 1.5;
  for (const [a, b] of data.court) ctx.stroke(path([place(a), place(b)]));
  if (!state.playing)
    for (const key of visible().filter((k) => k !== "truth"))
      for (const [point, flags] of objects()) {
        if (flags[state.frame] !== "1") continue;
        ctx.strokeStyle = colour(key);
        ctx.lineWidth = 1.5;
        ctx.stroke(path(Array.from({ length: data.steps }, (_, s) => place(at(key, state.frame, point, s + 1)))));
      }
  actors(ctx, place, state.focus === "all" ? 1.5 : 2.4, true);
  bar(ctx, w, h, scale);
}

function bar(ctx, w, h, scale) {
  const metres = [0.5, 1, 2, 5].findLast((m) => m * scale < w / 4) ?? 0.5;
  ctx.strokeStyle = ctx.fillStyle = colour("soft");
  ctx.lineWidth = 2;
  ctx.stroke(path([[14, h - 14], [14 + metres * scale, h - 14]]));
  ctx.font = `13px ${getComputedStyle(document.body).fontFamily}`;
  ctx.fillText(`${metres} m`, 14, h - 22);
}

const objects = () => [[0, scene.truth.ball], ...scene.truth.players.map((flags, i) => [1 + JOINTS * i, flags])];

// ---- close-ups of the way from step 1 to step 16 at this time
const PLANES = {
  top: { name: "上から", flat: ([x, y]) => [y, -x] }, // as in the court from above
  side: { name: "横から", flat: ([, y, z]) => [y, z] },
};

function trails() {
  const box = $("trails");
  const people = PLAYERS[view.slots.length];
  const cards = objects().map(([point, flags], i) => {
    const planes = i ? ["top"] : ["top", "side"];
    const card = el("article", { className: i ? "player" : "ball" },
      el("h3", { textContent: i ? `${people[view.slots[i - 1]]}（骨盤）` : "球" }), el("p"));
    const canvases = planes.map((plane) => {
      const name = `${card.firstChild.textContent}、${PLANES[plane].name}`;
      const canvas = el("canvas");
      canvas.setAttribute("role", "img");
      canvas.setAttribute("aria-label", name);
      watch.observe(canvas);
      return canvas;
    });
    card.append(el("div", { className: "planes" }, ...canvases));
    const draw = () => {
      const first = visible().findLast((key) => key !== "truth");
      const found = flags[state.frame] === "1";
      const gap = (step) => length(distance(at(first, state.frame, point, step), at("truth", state.frame, point)));
      card.children[1].textContent = !found
        ? "この時刻は正解がない"
        : first ? `正解まで ${gap(1)} → ${gap(data.steps)}（今 ${gap(state.step)}）` : "";
      canvases.forEach((canvas, j) => way(canvas, PLANES[planes[j]], point, found));
    };
    return { card, draw };
  });
  box.replaceChildren(...cards.map(({ card }) => card));
  scene.trails = cards.map(({ draw }) => draw);
}

function way(canvas, plane, point, found) {
  const [ctx, w, h] = fit(canvas);
  const f = state.frame;
  ctx.font = `13px ${getComputedStyle(document.body).fontFamily}`;
  ctx.fillStyle = colour("soft");
  ctx.fillText(plane.name, 8, 18);
  const keys = visible().filter((key) => key !== "truth");
  if (!found || !keys.length) return;
  const named = keys.at(-1); // the steps have numbers on one way only
  const ways = keys.map((key) =>
    Array.from({ length: data.steps }, (_, s) => plane.flat(at(key, f, point, s + 1))));
  const truth = plane.flat(at("truth", f, point));
  let { middle, half } = extent(ways.flat());
  half = Math.max(half, 0.03);
  const away = Math.max(...truth.map((x, i) => Math.abs(x - middle[i])));
  const inside = away < 4 * half; // otherwise only the direction, or the way would be a dot
  if (inside) ({ middle, half } = extent([...ways.flat(), truth]));
  const scale = (w / 2 - 30) / Math.max(half, 0.03);
  const place = ([x, y]) => [w / 2 + (x - middle[0]) * scale, h / 2 - (y - middle[1]) * scale];

  const unit = ticks(0, w / scale, 4).size;
  ctx.strokeStyle = colour("hair");
  ctx.lineWidth = 1;
  const [left, bottom] = [middle[0] - w / 2 / scale, middle[1] - h / 2 / scale];
  for (let i = Math.ceil(left / unit); i * unit < left + w / scale; i++)
    ctx.stroke(path([[place([i * unit, 0])[0], 0], [place([i * unit, 0])[0], h]]));
  for (let i = Math.ceil(bottom / unit); i * unit < bottom + h / scale; i++)
    ctx.stroke(path([[0, place([0, i * unit])[1]], [w, place([0, i * unit])[1]]]));
  ctx.fillStyle = colour("soft");
  ctx.fillText(`1 目盛 ${unit < 1 ? `${+(unit * 100).toFixed(1)} cm` : `${unit} m`}`, 8, h - 9);

  const eye = plane.flat(scene.centre);
  const ray = truth.map((x, i) => x - eye[i]);
  const size = Math.hypot(...ray);
  if (size > 1) {
    const [tx, ty] = place(truth), [dx, dy] = [(ray[0] / size) * 2 * w, (-ray[1] / size) * 2 * w];
    ctx.setLineDash([5, 4]);
    ctx.strokeStyle = colour("strong-hair");
    ctx.lineWidth = 1.2;
    ctx.stroke(path([[tx - dx * 50, ty - dy * 50], [tx + dx * 50, ty + dy * 50]]));
    ctx.setLineDash([]);
  }

  const labels = [];
  const taken = inside ? [place(truth)] : [];
  ways.forEach((own, k) => {
    const [key, spots] = [keys[k], own.map(place)];
    ctx.strokeStyle = ctx.fillStyle = colour(key);
    ctx.lineWidth = 2;
    ctx.stroke(path(spots));
    spots.forEach((p, s) => {
      const reads = data.reads[key].includes(s + 1);
      mark(ctx, p, s === 0 ? "open" : reads ? "read" : s === data.steps - 1 ? "end" : "step", colour(key));
    });
    if (key !== named) return;
    for (const s of [0, data.steps - 1, ...data.read.map((r) => r - 1)]) {
      const [x, y] = [spots[s][0] + 9, spots[s][1] - 8];
      if (taken.some((t) => Math.abs(t[0] - x) < 17 && Math.abs(t[1] - y) < 13)) continue;
      taken.push([x, y]);
      labels.push([String(s + 1), x, y]);
    }
  });
  ways.forEach((own) => {
    const [x, y] = place(own[state.step - 1]);
    ctx.strokeStyle = colour("ink");
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.arc(x, y, 9, 0, 7);
    ctx.stroke();
  });
  ctx.strokeStyle = colour("field");
  ctx.fillStyle = colour("ink");
  ctx.lineWidth = 4;
  for (const label of labels) {
    ctx.strokeText(...label);
    ctx.fillText(...label);
  }
  if (inside) {
    const [x, y] = place(truth);
    const cross = new Path2D(`M${x - 6} ${y - 6}L${x + 6} ${y + 6}M${x + 6} ${y - 6}L${x - 6} ${y + 6}`);
    line(ctx, cross, "truth", 2.5);
  } else {
    const [dx, dy] = [truth[0] - middle[0], middle[1] - truth[1]];
    const far = Math.hypot(dx, dy), edge = (w / 2 - 14) / Math.max(Math.abs(dx), Math.abs(dy));
    const [x, y] = [w / 2 + dx * edge, h / 2 + dy * edge], turn = Math.atan2(dy, dx);
    const head = path([-2.6, 0, 2.6].map((a) => a ? [x + 11 * Math.cos(turn + a), y + 11 * Math.sin(turn + a)] : [x, y]));
    line(ctx, head, "truth", 2.5);
    ctx.fillStyle = colour("ink");
    ctx.textAlign = x > w / 2 ? "right" : "left";
    ctx.fillText(`正解まで ${length(far)}`, x > w / 2 ? w - 8 : 8, y < h / 2 ? y + 26 : y - 18);
    ctx.textAlign = "left";
  }
}

function extent(places) {
  const span = [0, 1].map((i) => [Math.min(...places.map((p) => p[i])), Math.max(...places.map((p) => p[i]))]);
  return { middle: span.map(([a, b]) => (a + b) / 2), half: Math.max(...span.map(([a, b]) => (b - a) / 2)) };
}

function mark(ctx, [x, y], kind, tone) {
  ctx.beginPath();
  if (kind === "read") {
    for (const [a, b] of [[0, -6], [6, 0], [0, 6], [-6, 0]]) ctx.lineTo(x + a, y + b);
    ctx.closePath();
  } else ctx.arc(x, y, { open: 4.5, end: 5, step: 1.8 }[kind], 0, 7);
  ctx.fillStyle = kind === "open" ? colour("field") : tone;
  ctx.fill();
  if (kind === "step") return;
  ctx.strokeStyle = kind === "open" ? tone : colour("field");
  ctx.lineWidth = kind === "open" ? 2 : 1.5;
  ctx.stroke();
}

// ---- the video
function filmOf() {
  // The last drawing that this step or an earlier one has made.
  const drawn = state.film === "drawn" ? data.drawn.findLast((s) => s <= state.step) : undefined;
  return drawn === undefined ? "original" : `drawn-${String(drawn).padStart(2, "0")}`;
}

async function film() {
  const name = filmOf(), mine = scene, video = $("video");
  const step = Number(name.split("-")[1]);
  $("film-note").textContent = step
    ? `ステップ ${step} の推定を描いた映像。ステップ ${step + 1} が読む。`
    : state.film === "drawn" ? `元の映像。最初に描くのはステップ ${data.drawn[0]} の推定。` : "元の映像";
  if (video.dataset.film === name) return;
  if (!mine.films[name]) {
    try {
      mine.films[name] = await movie(mine.folder, name);
    } catch (error) {
      $("film-note").textContent = `読み込めない: ${error.message}`;
      return;
    }
    if (scene !== mine || filmOf() !== name) return;
  }
  video.dataset.film = name;
  video.src = mine.films[name];
  video.addEventListener("loadedmetadata", () => {
    seek();
    if (state.playing) video.play();
  }, { once: true });
}

const seek = () => ($("video").currentTime = (state.frame + 0.5) / FPS);

function follow(time) {
  if (state.playing && scene && !$("video").seeking) {
    state.frame = Math.min(view.frames - 1, Math.max(0, time));
    render();
  }
}

function listen() {
  const video = $("video");
  if (video.requestVideoFrameCallback) {
    const next = (_, frame) => {
      follow(Math.round(frame.mediaTime * FPS));
      video.requestVideoFrameCallback(next);
    };
    video.requestVideoFrameCallback(next);
  } else {
    const next = () => {
      follow(Math.floor(video.currentTime * FPS));
      requestAnimationFrame(next);
    };
    next();
  }
  video.addEventListener("ended", pause);
}

function pause() {
  if (state.playing) {
    state.playing = false;
    $("video").pause();
    seek(); // the picture may be one ahead of the drawing
  }
  $("play").textContent = "再生";
  $("trails").classList.remove("playing");
  if (scene) render();
}

function play() {
  if (!scene || $("status").textContent) return;
  if (state.playing) return pause();
  if (state.frame >= view.frames - 1) jump(0);
  state.playing = true;
  $("play").textContent = "止める";
  $("trails").classList.add("playing");
  $("video").play().catch(pause);
  render();
}

function jump(frame) {
  state.frame = Math.min(view.frames - 1, Math.max(0, frame));
  seek();
  render();
}

function go(step) {
  state.step = Math.min(data.steps, Math.max(1, step));
  if (scene) film();
  render();
}

function walk() {
  // One step after the other at this time, from the first one.
  const stop = () => {
    clearInterval(state.walking);
    state.walking = 0;
    $("walk").textContent = "順に送る";
  };
  if (state.walking) return stop();
  if (state.step === data.steps) go(1);
  $("walk").textContent = "止める";
  state.walking = setInterval(() => (state.step < data.steps ? go(state.step + 1) : stop()), 450);
}

// ---- everything on the page
let waiting = false;
function render() {
  if (waiting) return;
  waiting = true;
  requestAnimationFrame(() => {
    waiting = false;
    const reads = data.read.includes(state.step);
    $("step").value = state.step;
    $("step-now").replaceChildren(el("b", { textContent: `ステップ ${state.step}` }),
      el("small", { textContent: reads ? "描き直しを読む" : `全 ${data.steps} ステップ` }));
    if (!state.playing) graphs?.draw();
    if (!scene || $("status").textContent) return;
    $("time").value = state.frame;
    $("time-now").replaceChildren(el("b", { textContent: `${seconds(state.frame)} 秒` }),
      el("small", { textContent: scene.truth.ball[state.frame] === "1" ? `全 ${seconds(view.frames)} 秒` : "球の正解なし" }));
    drawFilm();
    drawCourt();
    if (!state.playing) scene.trails?.forEach((draw) => draw());
  });
}
const watch = new ResizeObserver(render);

const measured = (key, value, digits) => {
  const { unit } = numbers.metrics[key];
  return `${value.toFixed(digits ?? numbers.metrics[key].digits)} ${unit}`;
};
const coarse = (key) => Math.max(0, numbers.metrics[key].digits - 1);

function picked() {
  for (const button of $("views").querySelectorAll("button"))
    button.setAttribute("aria-current", button.dataset.id === view.id);
  location.hash = `v${view.id}`;
  const { metric, reasons } = view.why;
  const first = reasons.find((r) => r.metric === metric);
  const others = reasons.filter((r) => r !== first);
  $("reasons").replaceChildren(el("b", { textContent: view.name }), ...[first, ...others].map((r) => el("span", {
    textContent: `${SHORT[r.metric]} ${measured(r.metric, r.error)}（${r.of} 視点で、悪い方から ${r.rank} 番目）`,
  })));
  $("times").replaceChildren(`${SHORT[metric]}の誤差が大きい時刻`, ...first.times.map((t) => {
    const button = el("button", { type: "button", textContent: `${seconds(t.time)} 秒 ${measured(metric, t.error, coarse(metric))}` });
    button.addEventListener("click", () => (pause(), jump(t.time)));
    return button;
  }));
  state.view = view.id;
  graphs.view();
}

function controls() {
  for (const key of ["truth", ...order]) {
    const input = el("input", { type: "checkbox", id: `show-${key}`, checked: Boolean(state.shown[key]) });
    input.addEventListener("change", () => ((state.shown[key] = input.checked), render()));
    $("toggles").append(el("label", {}, input, swatch(key), names[key]));
  }
  choices("focus", "look", { all: "全体", near: "手前", far: "奥", ball: "球" }, "all", (key) => ((state.focus = key), render()));
  if (data.drawn.length)
    choices("films", "movie", { original: "元", drawn: "描き直し" }, "original", (key) => ((state.film = key), scene && film()));
  else $("films").hidden = true;
  const parts = Object.keys(numbers.sets);
  state.scope = parts.at(-1);
  choices("scope", "of", { ...Object.fromEntries(parts.map((p) => [p, `${p} の全体`])), view: "この視点" }, state.scope,
    (key) => ((state.scope = key), graphs.scope(), render()));
  for (const [key, [label, turn, tilt]] of Object.entries(SIDES)) {
    const button = el("button", { type: "button", id: `side-${key}`, textContent: label });
    button.addEventListener("click", () => (Object.assign(state, { turn: turn * RAD, tilt: tilt * RAD }), render()));
    $("sides").append(button);
  }
  $("court").addEventListener("pointerdown", (start) => {
    const { turn, tilt } = state, court = $("court");
    court.setPointerCapture(start.pointerId);
    const move = (event) => {
      state.turn = turn - (event.clientX - start.clientX) * 0.008;
      state.tilt = Math.min(Math.PI / 2, Math.max(0, tilt + (event.clientY - start.clientY) * 0.008));
      render();
    };
    const stop = () => {
      court.removeEventListener("pointermove", move);
      for (const end of ["pointerup", "pointercancel"]) court.removeEventListener(end, stop);
    };
    court.addEventListener("pointermove", move);
    for (const end of ["pointerup", "pointercancel"]) court.addEventListener(end, stop);
  });
  for (let s = 1; s <= data.steps; s++) {
    const tick = el("span", { textContent: s, className: data.read.includes(s) ? "read" : "" });
    tick.style.left = `${(100 * (s - 1)) / (data.steps - 1)}%`;
    $("step-ticks").append(tick);
  }
  $("step").max = data.steps;
  $("step").addEventListener("input", (event) => go(Number(event.target.value)));
  $("time").addEventListener("input", (event) => (state.playing && pause(), scene && jump(Number(event.target.value))));
  $("play").addEventListener("click", play);
  $("walk").addEventListener("click", walk);
  for (const node of document.querySelectorAll("details")) node.addEventListener("toggle", render);
  for (const node of document.querySelectorAll(".legend"))
    node.prepend(...order.map((key) => el("span", {}, swatch(key), names[key])));
  for (const node of document.querySelectorAll(".read-steps")) node.textContent = data.read.join("・");
  for (const node of document.querySelectorAll(".halfway:not(.swatch)")) node.hidden = !names.halfway;
  if (names.halfway) for (const node of document.querySelectorAll(".chosen-ends")) node.textContent = chosenEnds();
  for (const key of order)
    $("labels").append(el("dt", {}, swatch(key), names[key]), el("dd", { textContent: numbers.labels[key] }));
  $("jobs").textContent = jobs();
  document.addEventListener("keydown", (event) => {
    if (event.target.matches("input, button, summary, select") || event.ctrlKey || event.metaKey || event.altKey || !scene) return;
    const act = {
      ArrowLeft: () => (pause(), jump(state.frame - 1)),
      ArrowRight: () => (pause(), jump(state.frame + 1)),
      "[": () => go(state.step - 1),
      "]": () => go(state.step + 1),
      " ": play,
    }[event.key];
    if (act) {
      event.preventDefault();
      act();
    }
  });
  const repaint = () => ((colours = {}), render());
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", repaint);
  new MutationObserver(repaint).observe(document.documentElement, { attributeFilter: ["data-theme"] });
  for (const canvas of [$("overlay"), $("court")]) watch.observe(canvas);
}

/** Where the weights with the least loss end better than the last ones, from the means. */
function chosenEnds() {
  const found = Object.entries(numbers.sets).flatMap(([part, { scores }]) => Object.entries(SHORT).map(([key, name]) => {
    const [last, chosen] = [scores.main, scores.halfway].map((own) => own[key].mean.at(-1));
    return { name: `${part} ${name}`, chosen: chosen < last };
  }));
  const better = found.filter((one) => one.chosen).map((one) => one.name);
  if (!better.length) return `それでも、最後の誤差（${Object.values(SHORT).join("・")}）は、どちらの試合も 50,000 更新の方が小さい。`;
  if (better.length === found.length) return "最後の誤差は、どちらの試合も 3 つとも 20,000 更新の方が小さい。";
  return `最後の誤差が 20,000 更新の方が小さいのは、${better.join("、")}だけ。`;
}

/** The tables of the study are of another job, which made the registered generation too. */
function jobs() {
  const gaps = (own) => Object.entries(own)
    .map(([key, value]) => {
      const { digits, unit } = numbers.metrics[key], least = 10 ** -digits; // as the tables show it
      return `${SHORT[key]} ${value < least ? `${least.toFixed(digits)} ${unit} 未満` : `${value.toFixed(digits)} ${unit}`}`;
    }).join("・");
  const first = numbers.first.same_bits ? "ビット単位で同じ"
    : `ビット単位では同じでなく、視点の平均の違いは最大で ${gaps(numbers.first.largest)}`;
  const ends = Object.entries(numbers.apart).map(([part, own]) => `${part} で ${gaps(own)}`).join("、");
  return "「描き直しあり」の数値は、成績として報告する評価とは別のジョブが、同じ生成をやり直した値。"
    + `2 つのジョブのステップ 1 の推定は、${first}。最後の誤差の平均の差は、${ends}。`;
}

function picker() {
  for (const part of Object.keys(numbers.sets)) {
    const buttons = data.views.filter((v) => v.set === part).map((v) => {
      const { metric, role, reasons } = v.why;
      const { error } = reasons.find((r) => r.metric === metric);
      const button = el("button", { type: "button", title: v.name },
        el("b", { textContent: `${SHORT[metric]} ${ROLES[role]}` }),
        el("span", { textContent: measured(metric, error, coarse(metric)) }));
      button.dataset.id = v.id;
      button.addEventListener("click", () => open(v));
      return button;
    });
    $("views").append(el("section", {}, el("h3", { textContent: part }), ...buttons));
  }
}

async function record(name) {
  const answer = await fetch(name);
  if (!answer.ok) throw new Error(`${name}: ${answer.status}`);
  return answer.json();
}

async function start() {
  [data, numbers] = await Promise.all(["data.json", "numbers.json"].map(record));
  order = data.generations;
  names = { truth: "正解", ...Object.fromEntries(order.map((key) => [key, NAMES[key]])) };
  $("trial").hidden = !data.trial;
  if (data.trial) document.documentElement.style.setProperty("--banner", `${$("trial").offsetHeight}px`);
  controls();
  graphs = charts({ data, numbers, order, names, watch, go, state });
  picker();
  listen();
  const wanted = () => data.views.find((v) => location.hash === `#v${v.id}`);
  window.addEventListener("hashchange", () => wanted() && wanted() !== view && open(wanted()));
  await open(wanted() ?? data.views[0]);
}

start().catch((error) => ($("status").textContent = `読み込めない: ${error.message}`));
