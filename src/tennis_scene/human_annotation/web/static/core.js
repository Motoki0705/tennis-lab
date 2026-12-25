// Time, frame and geometry rules shared by every part of the page. No DOM access.
export function clamp(value, low, high) { return Math.min(high, Math.max(low, value)); }

// Python's round() sends ties to the even neighbour. The exporter maps frames with it,
// so the picture shown for a time must be chosen by the same rule.
export function roundHalfEven(value) {
  const floor = Math.floor(value), rest = value - floor;
  if (rest === 0.5) return floor % 2 === 0 ? floor : floor + 1;
  return rest > 0.5 ? floor + 1 : floor;
}

// The source frame shown at a shared time (local = shared + offset), or null outside the recording.
export function frameAt(source, time) {
  const index = roundHalfEven((time + source.offset_sec) * source.fps);
  return index >= 0 && index < source.frame_count ? index : null;
}
export function timeOfFrame(source, index) { return index / source.fps - source.offset_sec; }
// Seeking into a frame's display interval, away from its ends, avoids landing on a neighbour.
export function insideFrame(index, fps, part = 0.5) { return (index + part) / fps; }
export function frameOfMediaTime(mediaTime, fps) { return Math.round(mediaTime * fps); }

export function clock(value, digits = 2) {
  const scale = 10 ** digits, total = Math.round(Math.abs(value) * scale);
  const seconds = Math.floor(total / scale), pad = number => String(number).padStart(2, '0');
  const hours = Math.floor(seconds / 3600), minutes = Math.floor(seconds / 60) % 60;
  const fraction = digits ? '.' + String(total % scale).padStart(digits, '0') : '';
  return (value < 0 && total ? '−' : '') + (hours ? `${hours}:${pad(minutes)}` : minutes)
    + `:${pad(seconds % 60)}${fraction}`;
}
// "14:07", "1:02:03.5" or plain seconds, including full-width input; null when it is not a time.
export function parseClock(text) {
  const plain = text.normalize('NFKC').trim().replace(/^[−–ー]/, '-');
  const match = plain.match(/^(-?)(?:(?:(\d+):)?(\d+):)?(\d+(?:\.\d*)?)$/);
  if (!match) return null;
  const [, sign, hours, minutes, seconds] = match;
  return (sign ? -1 : 1) * (Number(hours ?? 0) * 3600 + Number(minutes ?? 0) * 60 + Number(seconds));
}
export function duration(seconds) {
  if (seconds < 60) return `${seconds.toFixed(1)}秒`;
  const total = Math.round(seconds);
  return `${Math.floor(total / 60)}分${String(total % 60).padStart(2, '0')}秒`;
}

// Percent geometry of a range (or a point when start === end) inside the visible window
// [lo, hi]; null when nothing of it is visible.
export function segmentPercent(start, end, [lo, hi]) {
  if (!(hi > lo)) throw new RangeError('Timeline view must have a positive span');
  if (!(end >= start)) throw new RangeError('Segment end must not precede its start');
  const left = Math.max(start, lo), right = Math.min(end, hi);
  if (start === end ? start < lo || start > hi : right <= left) return null;
  return {left: 100 * (left - lo) / (hi - lo), width: 100 * (right - left) / (hi - lo)};
}
const SHORTEST_VIEW = 0.5;
// A window of the requested span kept inside the extent.
export function fitWindow(start, span, [lo, hi]) {
  const width = clamp(span, Math.min(SHORTEST_VIEW, hi - lo), hi - lo);
  const left = clamp(start, lo, hi - width);
  return [left, left + width];
}
// Zoom while the anchor time keeps its place on screen.
export function zoomWindow([lo, hi], factor, anchor, extent) {
  const full = extent[1] - extent[0];
  const span = clamp((hi - lo) * factor, Math.min(SHORTEST_VIEW, full), full);
  return fitWindow(anchor - span * (anchor - lo) / (hi - lo), span, extent);
}
// Distance between labelled ticks that leaves room for the labels.
export function tickStep(span, pixels, room = 90) {
  const wanted = span * room / pixels;
  return [0.1, 0.2, 0.5, 1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 1800].find(step => step >= wanted) ?? 3600;
}

// Magnification of one picture around the pointer. Offsets are fractions of the picture size.
export function zoomPicture(view, factor, anchorX, anchorY) {
  if (!Number.isFinite(factor) || factor <= 0) throw new RangeError('Zoom factor must be positive and finite');
  const scale = clamp(view.scale * factor, 1, 8), ratio = scale / view.scale;
  const x = clamp(anchorX, 0, 1), y = clamp(anchorY, 0, 1);
  return {scale,
    offsetX: clamp(x - (x - view.offsetX) * ratio, 1 - scale, 0),
    offsetY: clamp(y - (y - view.offsetY) * ratio, 1 - scale, 0)};
}
export function panPicture(view, dx, dy) {
  return {scale: view.scale, offsetX: clamp(view.offsetX + dx, 1 - view.scale, 0),
    offsetY: clamp(view.offsetY + dy, 1 - view.scale, 0)};
}

// ---- shared clock
export function coverage(source) { return [-source.offset_sec, source.duration_sec - source.offset_sec]; }
// The project as it would look with other offsets, for adjusting before saving.
export function withOffsets(project, offsets) {
  const sources = project.sources.map((source, index) => ({...source, offset_sec: offsets[index]}));
  const ranges = sources.map(coverage), starts = ranges.map(([start]) => start), ends = ranges.map(([, end]) => end);
  return {...project, sources, extent: [Math.min(...starts), Math.max(...ends)],
    common: [Math.max(...starts), Math.min(...ends)]};
}

// ---- clips
export function ordered(clips) { return [...clips].sort((a, b) => a.start_sec - b.start_sec); }
// "clip_012" is told from its neighbours by the number alone; a name given by a person is kept whole.
export function shortName(name) { return name.match(/^clip_(\d+)$/)?.[1] ?? name; }
export function placeIn(clips, name) { return `${name}（${ordered(clips).findIndex(clip => clip.name === name) + 1} / ${clips.length}）`; }
// Why a clip needs attention: clip name -> messages. The exporter needs every camera for the whole clip.
export function clipProblems(project) {
  const problems = new Map(), add = (clip, message) =>
    problems.set(clip.name, [...(problems.get(clip.name) ?? []), message]);
  const clips = ordered(project.clips);
  clips.forEach((clip, index) => {
    for (const other of clips.slice(index + 1)) {
      if (other.start_sec >= clip.end_sec) break;
      add(clip, `${other.name} と重なっています`); add(other, `${clip.name} と重なっています`);
    }
    const missing = project.sources.filter(source => {
      const [start, end] = coverage(source), half = 0.5 / source.fps;
      return clip.start_sec < start - half || clip.end_sec > end + half;
    }).map(source => source.camera_id);
    if (missing.length) add(clip, `${missing.join('・')} に映っていない時間があります`);
  });
  return problems;
}
// What an undo or redo changed, for telling the person: {text, clip} (clip: a name to show, or null).
export function changeBetween(before, after) {
  const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);
  const old = new Map(before.clips.map(clip => [clip.name, clip])), now = new Map(after.clips.map(clip => [clip.name, clip]));
  const added = after.clips.filter(clip => !old.has(clip.name)), removed = before.clips.filter(clip => !now.has(clip.name));
  if (added.length === 1 && removed.length === 1) return {text: `${removed[0].name} の名前が ${added[0].name} になりました`, clip: added[0].name};
  if (added.length) return {text: `${added.map(clip => clip.name).join('、')} が戻りました`, clip: added[0].name};
  if (removed.length) return {text: `${removed.map(clip => clip.name).join('、')} がなくなりました`, clip: null};
  if (!same(before.sources.map(source => source.offset_sec), after.sources.map(source => source.offset_sec))) return {text: 'カメラの時差が変わりました', clip: null};
  if (!same(before.match, after.match)) return {text: '試合の設定が変わりました', clip: null};
  const moved = after.clips.find(clip => clip.start_sec !== old.get(clip.name).start_sec || clip.end_sec !== old.get(clip.name).end_sec);
  if (moved) return {text: `${moved.name} の区間が変わりました`, clip: moved.name};
  const scored = ordered(after.clips).find(clip => !same(clip.score, old.get(clip.name).score));
  return scored ? {text: `${scored.name} のカウントが変わりました`, clip: scored.name} : {text: '内容は同じです', clip: null};
}
// The next clip that still needs a decision, searching forward first and then from the beginning.
export function nextUndecided(clips, name) {
  const list = ordered(clips), from = list.findIndex(clip => clip.name === name) + 1;
  return [...list.slice(from), ...list.slice(0, from)]
    .find(clip => clip.name !== name && (!clip.score || clip.score.status === 'auto')) ?? null;
}
