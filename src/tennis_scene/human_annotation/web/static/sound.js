// The recordings' sound as drawings: how far each moment rises above its background, in dB.
import {clamp} from './core.js';

const HIT_DB = 14; // rise that counts as an impact when moving from hit to hit
const HIT_GAP_SEC = 0.25;
const SPREAD = 2; // samples; the same impact reaches the cameras up to a few hundredths apart

export class Sound {
  constructor(cameras) { this.tracks = Array(cameras).fill(null); this.version = 0; }
  // bytes: one unsigned byte per envelope sample
  add(camera, bytes, rate, dbPerStep) {
    this.tracks[camera] = {bytes, rate, dbPerStep}; ++this.version;
  }
  get empty() { return this.tracks.every(track => track === null); }

  // Loudest rise in each of `count` equal parts of the shared interval [lo, hi].
  camera(index, source, [lo, hi], count) {
    const track = this.tracks[index];
    if (!track) return null;
    return peaks(position => track.bytes[position] * track.dbPerStep, track.bytes.length, track.rate,
      lo + source.offset_sec, hi + source.offset_sec, count);
  }
  // All cameras averaged on the shared clock: impacts on this court are heard by every camera.
  mixed(project, [lo, hi], count) {
    const mix = this.mix(project);
    return mix && peaks(position => mix.values[position], mix.values.length, mix.rate, lo - mix.start, hi - mix.start, count);
  }
  mix(project) {
    if (this.empty) return null;
    const key = [this.version, ...project.sources.map(source => source.offset_sec)].join();
    if (this.cached?.key === key) return this.cached;
    const {rate} = this.tracks.find(Boolean), [start, end] = project.extent;
    const values = new Float32Array(Math.max(1, Math.ceil((end - start) * rate))), heard = new Uint8Array(values.length);
    this.tracks.forEach((track, index) => {
      if (!track) return;
      const shift = Math.round((start + project.sources[index].offset_sec) * rate), {bytes, dbPerStep} = track;
      const from = Math.max(0, -shift), to = Math.min(values.length, bytes.length - shift);
      for (let i = from; i < to; i++) {
        let loudest = 0;
        for (let j = Math.max(0, i + shift - SPREAD); j <= Math.min(bytes.length - 1, i + shift + SPREAD); j++) {
          if (bytes[j] > loudest) loudest = bytes[j];
        }
        values[i] += loudest * dbPerStep; heard[i]++;
      }
    });
    for (let i = 0; i < values.length; i++) if (heard[i] > 1) values[i] /= heard[i];
    this.cached = {key, start, rate, values};
    return this.cached;
  }
  // Time of the next (direction 1) or previous (-1) impact, or null. An impact is the loudest
  // moment within HIT_GAP_SEC, so starting just beside one never finds the same one again.
  nextHit(project, time, direction) {
    const mix = this.mix(project);
    if (!mix) return null;
    const {values, rate, start} = mix, gap = Math.round(HIT_GAP_SEC * rate);
    for (let i = Math.round((time - start) * rate) + direction * (SPREAD + 1); i >= 0 && i < values.length; i += direction) {
      if (values[i] < HIT_DB) continue;
      let peak = true;
      for (let j = Math.max(0, i - gap); peak && j <= Math.min(values.length - 1, i + gap); j++) {
        peak = j < i ? values[j] < values[i] : values[j] <= values[i];
      }
      if (!peak) continue;
      let last = i; // the loudest moment is as wide as SPREAD; its middle is the impact
      while (values[last + 1] === values[i]) last++;
      return start + (i + last) / 2 / rate;
    }
    return null;
  }
}

function peaks(value, length, rate, lo, hi, count) {
  const result = new Float32Array(count), perPart = (hi - lo) * rate / count;
  for (let part = 0; part < count; part++) {
    const from = Math.floor(lo * rate + part * perPart);
    const to = Math.max(from + 1, Math.floor(lo * rate + (part + 1) * perPart));
    let loudest = from >= length || to <= 0 ? NaN : 0;
    for (let i = clamp(from, 0, length); i < Math.min(to, length); i++) loudest = Math.max(loudest, value(i));
    result[part] = loudest;
  }
  return result; // NaN where nothing was recorded
}
