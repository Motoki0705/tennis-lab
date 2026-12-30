// The numbers of the study: ends, curves over the steps, and the table.
// A measure has 17 values: the estimates of the 16 steps, and the scene at the end. For a
// move, value i belongs to the way from estimate i to estimate i + 1.
import { $, el, svg, swatch, tint } from "./dom.js";
import { ticks } from "./scene.js";

const BETTER = { low: "低い方が良い", high: "高い方が良い", one: "1 が教師と同じ" };
const PAD = { left: 60, right: 12, top: 8, bottom: 22 };
const signed = (x, digits = 1) => (x > 0 ? "+" : x < 0 ? "−" : "") + Math.abs(x).toFixed(digits);
const show = (v, metric, unit = true) =>
  v === null || v === undefined ? "—" : `${v.toFixed(metric.digits)}${unit && metric.unit ? ` ${metric.unit}` : ""}`;
const wide = (cell, i, metric) =>
  cell.low && cell.low[i] !== null ? ` [${show(cell.low[i], metric, false)}, ${show(cell.high[i], metric, false)}]` : "";

export function charts({ data, numbers, order, names, watch, go, state }) {
  const drawn = new Map(); // svg element -> how to draw it
  const last = data.steps - 1;

  // One view, or the mean over a whole set. Both give cells { mean, low?, high? }.
  function scope(name) {
    const set = numbers.sets[name];
    const own = set ?? numbers.views[state.view];
    return {
      name: set ? `${name} の全体` : "この視点",
      more: set ? `${set.clips} クリップ・${set.views} 視点` : "",
      teacher: own.teacher,
      cell: (key, metric) => {
        const found = own.scores[key][metric];
        return found && (set ? found : { mean: found });
      },
    };
  }
  const scopes = () => ["view", ...Object.keys(numbers.sets)].map(scope);

  function add(box, picture, draw) {
    drawn.set(picture, draw);
    watch.observe(picture);
    return box;
  }

  // ---- the first step beside the end
  function compare() {
    $("compare").replaceChildren(...numbers.places.errors.map((key) => {
      const metric = numbers.metrics[key];
      const sets = Object.keys(numbers.sets).map((name) => [name, scope(name)]);
      const rows = sets.flatMap(([name, its]) => [{ name, more: its.more }, ...order.map((own) => {
        const { mean } = its.cell(own, key);
        return { own, first: mean[0], end: mean.at(-1) };
      })]);
      const picture = svg("svg", { role: "img", "aria-label": rows.map((r) => r.own
        ? `${names[r.own]} ${show(r.first, metric)} から ${show(r.end, metric)}` : r.name).join("、") });
      return add(el("figure", {}, el("h3", { textContent: metric.title }), picture), picture,
        () => ends(picture, rows, metric));
    }));
  }

  function ends(picture, rows, metric) {
    const w = picture.clientWidth;
    const values = rows.flatMap((r) => (r.own ? [r.first, r.end] : [])).filter((v) => v !== null);
    if (!w || !values.length) return;
    const small = w < 380; // then the values stand above, for the registered generation only
    const [left, right] = [104, w - (small ? 72 : 184)];
    let [low, high] = [Math.min(...values), Math.max(...values)];
    const room = Math.max((high - low) * 0.08, high * 0.01);
    [low, high] = [low - room, high + room];
    const x = (v) => left + ((v - low) / (high - low)) * (right - left);
    const nodes = [];
    const bottom = rows.reduce((sum, row) => sum + (row.own ? 23 : 24), 8);
    picture.style.height = `${bottom + 20}px`;
    const scale = ticks(low, high, 2);
    let written = -Infinity;
    for (const v of scale.values) {
      nodes.push(svg("line", { class: "grid", x1: x(v), x2: x(v), y1: 4, y2: bottom }));
      if (x(v) - written < 40) continue;
      written = x(v);
      nodes.push(svg("text", { x: x(v), y: bottom + 16, "text-anchor": "middle" }, v.toFixed(scale.digits)));
    }
    const both = (row) => `${show(row.first, metric, false)} → ${show(row.end, metric, false)}`;
    let y = 0;
    for (const row of rows) {
      y += row.own ? 23 : 24;
      if (!row.own) {
        nodes.push(svg("text", { x: 0, y: y - 6, class: "strong" }, row.name));
        const main = rows.find((r, i) => i > rows.indexOf(row) && r.own === "main");
        if (small && main.first !== null)
          nodes.push(svg("text", { x: w, y: y - 6, "text-anchor": "end", class: "strong" }, both(main)));
        continue;
      }
      const at = y - 9, strong = row.own === "main" ? "strong" : "";
      nodes.push(svg("text", { x: 0, y: at + 5, class: strong }, names[row.own]));
      if (row.first === null || row.end === null) continue;
      nodes.push(tint(svg("line", { class: "bond", x1: x(row.first), x2: x(row.end), y1: at, y2: at }), row.own));
      nodes.push(tint(svg("circle", { class: "dot", cx: x(row.end), cy: at, r: 6.5 }), row.own));
      nodes.push(tint(svg("circle", { class: "first", cx: x(row.first), cy: at, r: 4.5 }), row.own));
      const change = `${signed((row.end / row.first - 1) * 100)} %`;
      nodes.push(svg("text", { x: w, y: at + 5, "text-anchor": "end", class: strong }, change));
      if (!small) nodes.push(svg("text", { x: w - 66, y: at + 5, "text-anchor": "end", class: strong }, both(row)));
    }
    picture.replaceChildren(...nodes);
  }

  // ---- values over the steps
  function curve(key, its, title, lines) {
    const metric = numbers.metrics[key];
    const own = lines ?? order.map((name) => ({ name, label: names[name], cell: its.cell(name, key) }));
    const picture = svg("svg", { role: "img", "aria-label": `${metric.title}、${its.name}` });
    if (own.some((line) => !line.cell)) return null;
    const caption = el("figcaption", {}, el("b", { textContent: metric.title }), ...title);
    const reference = lines ? undefined : its.teacher[key] ?? (metric.better === "one" ? 1 : undefined);
    const zero = Boolean(lines) || key.startsWith("gain_") || key.startsWith("cosine_");
    const draw = () => plot(picture, own, metric, { reference, zero });
    picture.addEventListener("pointermove", (event) => point(event, picture, own, metric, its, reference));
    picture.addEventListener("pointerleave", () => ($("tip").hidden = true));
    picture.addEventListener("click", (event) => go(stepAt(event, picture)));
    return add(el("figure", {}, caption, picture), picture, draw);
  }

  const across = (w, i) => PAD.left + (i / last) * (w - PAD.left - PAD.right);
  function stepAt(event, picture) {
    const { left, width } = picture.getBoundingClientRect();
    const share = (event.clientX - left - PAD.left) / (width - PAD.left - PAD.right);
    return Math.min(data.steps, Math.max(1, Math.round(share * last) + 1));
  }

  function plot(picture, lines, metric, { reference, zero }) {
    const [w, h] = [picture.clientWidth, picture.clientHeight];
    const cut = (values) => (values ?? []).slice(0, data.steps);
    const band = lines.length === 1;
    const all = lines.flatMap(({ cell }) => [cell.mean, ...(band ? [cell.low, cell.high] : [])].flatMap(cut));
    if (reference !== undefined) all.push(reference);
    if (zero) all.push(0);
    const found = all.filter((v) => v !== null);
    if (!w) return;
    if (!found.length) {
      picture.replaceChildren(svg("text", { x: PAD.left, y: h / 2 }, "値がない"));
      return;
    }
    let [low, high] = [Math.min(...found), Math.max(...found)];
    // A change of a few parts in a hundred, or below the digits, must not look like a cliff.
    const least = Math.max(0.03 * Math.max(Math.abs(low), Math.abs(high)), 4 * 10 ** -metric.digits);
    const room = Math.max((high - low) * 0.1, (least - (high - low)) / 2);
    [low, high] = [low - room, high + room];
    const up = (v) => h - PAD.bottom - ((v - low) / (high - low)) * (h - PAD.top - PAD.bottom);
    const nodes = [];
    const flat = (name, v) => svg("line", { class: name, x1: PAD.left, x2: w - PAD.right, y1: up(v), y2: up(v) });
    const scale = ticks(low, high, 3);
    for (const v of scale.values)
      nodes.push(flat(zero && Math.abs(v) < 1e-12 ? "zero" : "grid", v),
        svg("text", { x: PAD.left - 7, y: up(v) + 4.5, "text-anchor": "end" }, signedAxis(v, scale.digits)));
    for (let i = 0; i <= last; i++) {
      const read = data.read.includes(i + 1), x = across(w, i);
      if (read) nodes.push(svg("line", { class: "grid read", x1: x, x2: x, y1: PAD.top, y2: h - PAD.bottom }));
      if (read || i === 0 || i === last)
        nodes.push(svg("text", { class: read ? "read" : "", x, y: h - 5, "text-anchor": "middle" }, i + 1));
    }
    const now = across(w, state.step - 1);
    nodes.push(svg("line", { class: "now", x1: now, x2: now, y1: PAD.top, y2: h - PAD.bottom }));
    if (reference !== undefined) {
      const y = up(reference);
      nodes.push(flat("reference", reference),
        svg("text", { x: w - PAD.right, y: y < PAD.top + 16 ? y + 15 : y - 5, "text-anchor": "end" }, `教師 ${+reference.toFixed(metric.digits)}`));
    }
    for (const { name, cell } of [...lines].reverse()) {
      const spots = cut(cell.mean).map((v, i) => (v === null ? null : [across(w, i), up(v)]));
      if (band && cell.low) {
        const edge = (values) => cut(values).map((v, i) => (v === null ? null : `${across(w, i)} ${up(v)}`)).filter(Boolean);
        const around = [...edge(cell.high), ...edge(cell.low).reverse()];
        if (around.length) nodes.push(tint(svg("path", { class: "band", d: `M${around.join("L")}z` }), name));
      }
      const d = spots.map((p, i) => (p ? `${spots[i - 1] ? "L" : "M"}${p[0]} ${p[1]}` : "")).join("");
      nodes.push(tint(svg("path", { class: "series", d }), name));
      for (const s of data.reads[name] ?? []) {
        if (!spots[s - 1]) continue;
        const [x, y] = spots[s - 1];
        nodes.push(tint(svg("path", { class: "dot", d: `M${x} ${y - 6}L${x + 6} ${y}L${x} ${y + 6}L${x - 6} ${y}z` }), name));
      }
      const here = spots[state.step - 1];
      if (here) nodes.push(tint(svg("circle", { class: "dot", cx: here[0], cy: here[1], r: 5 }), name));
    }
    picture.replaceChildren(...nodes);
  }
  const signedAxis = (v, digits) => (Math.abs(v) < 1e-12 ? "0" : v < 0 ? `−${(-v).toFixed(digits)}` : v.toFixed(digits));

  function point(event, picture, lines, metric, its, reference) {
    const step = stepAt(event, picture), tip = $("tip");
    const when = metric.of === "move" ? (step === 1 ? "ステップ 1（前のステップがない）" : `ステップ ${step - 1} → ${step}`) : `ステップ ${step}`;
    tip.replaceChildren(`${its.name}、${when}`, ...lines.map(({ name, label, cell }) =>
      el("div", {}, swatch(name), el("b", { textContent: show(cell.mean[step - 1], metric) + wide(cell, step - 1, metric) }), label)));
    if (reference !== undefined) tip.append(el("div", {}, el("b", { textContent: show(reference, metric) }), "教師"));
    tip.hidden = false;
    const { width, height } = tip.getBoundingClientRect();
    tip.style.left = `${Math.min(window.innerWidth - width - 8, Math.max(8, event.clientX + 14))}px`;
    tip.style.top = `${Math.max(8, event.clientY - height - 14)}px`;
  }

  // ---- where they stand
  const fill = (id, figures) => {
    for (const old of $(id).querySelectorAll("svg")) drawn.delete(old), watch.unobserve(old);
    $(id).replaceChildren(...figures.filter(Boolean));
  };
  const own = (its, key) => {
    const { mean } = its.cell("main", key), metric = numbers.metrics[key];
    return mean[0] === null ? "" : `${show(mean[0], metric)} → ${show(mean.at(-1), metric)}（${signed((mean.at(-1) / mean[0] - 1) * 100)} %）`;
  };
  const known = (keys) => keys.filter((key) => key in numbers.metrics);

  function errors() {
    const line = (its, key) => [el("br"), its.more ? `${its.name}（${its.more}）` : `${its.name} ${own(its, key)}`];
    for (const place of ["errors", "projected"])
      fill(place, known(numbers.places[place]).flatMap((key) => scopes().map((its) => curve(key, its, line(its, key)))));
  }

  function differences() {
    fill("difference", Object.entries(numbers.sets).flatMap(([name, set]) => numbers.places.errors.map((key) =>
      curve(key, { name, teacher: {} }, [el("br"), name],
        [{ name: "main", label: "差", cell: set.difference[key] }]))));
  }

  const taken = new Set(Object.values(numbers.places).flat());
  function lower() {
    const its = scope(state.scope);
    const line = (key) => {
      const { unit, better } = numbers.metrics[key];
      return [el("br"), [unit, BETTER[better]].filter(Boolean).join("、") || "\u00a0"];
    };
    const rest = Object.keys(numbers.metrics).filter((key) => !taken.has(key));
    for (const [id, keys] of [["moves", numbers.places.moves], ["natural", numbers.places.natural], ["rest", rest]])
      fill(id, known(keys).map((key) => curve(key, its, line(key))));
  }

  function table() {
    const metric = numbers.metrics[$("measure").value], key = $("measure").value;
    const its = scopes(), steps = data.steps + 1;
    const head = el("tr", {}, el("th", { className: "name", textContent: "ステップ" }), ...its.flatMap((s) =>
      order.map((name) => el("th", {}, s.name, el("br"), names[name]))));
    const rows = Array.from({ length: steps }, (_, i) => el("tr", {},
      el("td", { className: "name", textContent: i < data.steps ? (metric.of === "move" ? (i ? `${i} → ${i + 1}` : "1") : String(i + 1)) : "x₁" }),
      ...its.flatMap((s) => order.map((name) => {
        const cell = s.cell(name, key);
        return el("td", { textContent: cell ? show(cell.mean[i], metric, false) + wide(cell, i, metric) : "—" });
      }))));
    $("table").replaceChildren(el("table", {}, el("thead", {}, head), el("tbody", {}, ...rows)));
  }

  for (const [key, metric] of Object.entries(numbers.metrics))
    $("measure").append(el("option", { value: key, textContent: metric.title }));
  $("measure").addEventListener("change", table);
  $("missing").hidden = !numbers.missing.length;
  $("missing").textContent = `集計にない値: ${numbers.missing.join("、")}`;
  compare();
  differences();

  return {
    view: () => (errors(), lower(), table()), // another view is shown
    scope: lower, // the lower charts are of another view or set
    draw: () => drawn.forEach((draw, picture) => picture.clientWidth && draw()),
  };
}
