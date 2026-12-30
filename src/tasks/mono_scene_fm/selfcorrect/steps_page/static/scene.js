// What the page computes from its files. No drawing here, so that node can check it.

// The way back from pack.py: zigzag LEB128 of differences over time in the first step,
// and to the step before in every later one. Whole millimetres.
export function unpack({ shape, mm }) {
  const [steps, frames, points, axes] = shape;
  const bytes = Uint8Array.from(atob(mm), (c) => c.charCodeAt(0));
  const values = new Int32Array(steps * frames * points * axes);
  const row = points * axes;
  const step = frames * row;
  let at = 0;
  for (let i = 0; i < values.length; i++) {
    let left = 0, shift = 0, byte;
    do {
      byte = bytes[at++];
      left |= (byte & 127) << shift;
      shift += 7;
    } while (byte & 128);
    const change = (left >>> 1) ^ -(left & 1);
    values[i] = change + (i >= step ? values[i - step] : i >= row ? values[i - row] : 0);
  }
  if (at !== bytes.length) throw new Error("The points are not complete");
  const get = (s, f, p) => {
    const i = (s * frames + f) * row + p * axes;
    return [values[i] / 1000, values[i + 1] / 1000, values[i + 2] / 1000];
  };
  return { steps, frames, points, get };
}

// The pinhole camera of the scoring: pixels of the 768 x 448 picture, whole at the
// middle of a pixel. The third value says whether the point is before the camera.
export function projector({ K, R, t }) {
  return (x, y, z) => {
    const c = R.map((r, i) => r[0] * x + r[1] * y + r[2] * z + t[i]);
    const [u, v, w] = K.map((k) => k[0] * c[0] + k[1] * c[1] + k[2] * c[2]);
    return [u / w, v / w, c[2] > 1e-6];
  };
}

export function centreOf({ R, t }) {
  return [0, 1, 2].map((i) => -(R[0][i] * t[0] + R[1][i] * t[1] + R[2][i] * t[2]));
}

// The court from any side, without perspective. ``turn`` 90 looks along the net, with
// the length of the court to the right. ``tilt`` 90 looks from above.
export function courtView(turn, tilt) {
  const [ct, st] = [Math.cos(turn), Math.sin(turn)];
  const [cp, sp] = [Math.cos(tilt), Math.sin(tilt)];
  return ([x, y, z]) => [x * ct + y * st, z * cp + (y * ct - x * st) * sp];
}

export const distance = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);

// The coarsest round values with at least ``least`` of them in the range.
export function ticks(low, high, least) {
  for (let power = 10 ** Math.ceil(Math.log10(high - low)); ; power /= 10)
    for (const size of [5, 2, 1].map((m) => m * power)) {
      const [first, last] = [Math.ceil(low / size - 1e-9), Math.floor(high / size + 1e-9)];
      if (last - first + 1 < least) continue;
      return {
        values: Array.from({ length: last - first + 1 }, (_, i) => (first + i) * size),
        digits: Math.max(0, -Math.floor(Math.log10(size) + 1e-9)),
        size,
      };
    }
}
