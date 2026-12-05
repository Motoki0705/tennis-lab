/**
 * Colours of the 3D stage. The stage is dark so that thin lines stay legible;
 * the categorical slots are the dark-surface steps of the app palette, in the
 * app's fixed order. Validated against the court surface (#1c3431) with the
 * dataviz palette validator: every slot >= 3:1, worst adjacent CVD ΔE 10.1,
 * normal-vision ΔE 21.1 (2026-12-05).
 *
 * Slots 1 and 2 are pair A and pair B everywhere in the app, so other
 * categorical dimensions (point outcome, ...) start at slot 3.
 */
export const STAGE = {
  backgroundTop: "#13242a",
  backgroundBottom: "#0b1518",
  apron: "#16292b",
  court: "#1c3431",
  line: "#e9f1ee",
  net: "#d8e2df",
  netMesh: "#0c1517",
  /** Text on the stage. */
  ink: "#efefef",
  inkSecondary: "#9fb0ad",
} as const;

export const SLOT = {
  blue: "#338ced",
  orange: "#e76624",
  aqua: "#00a888",
  yellow: "#d28e05",
  magenta: "#e24d8b",
  green: "#0aac23",
  violet: "#9887ef",
  red: "#eb6263",
} as const;

/** Fixed categorical order. A ninth category folds into "other"; it is never generated. */
export const CATEGORICAL = [
  SLOT.blue,
  SLOT.orange,
  SLOT.aqua,
  SLOT.yellow,
  SLOT.magenta,
  SLOT.green,
  SLOT.violet,
  SLOT.red,
] as const;

/** Unknown or unresolved data: neutral, never a category hue. */
export const NEUTRAL = "#8a9a97";

export const SIDE_COLOR = { A: SLOT.blue, B: SLOT.orange } as const;

/** Reserved status colour for an out call; always paired with a square mark (`landing.ts`). 3.0:1 on the court. */
export const OUT_MARK = "#dc3c3d";

/**
 * Sequential ramps for density (dark stage: low = dark, high = light).
 * Steps from the app's blue and orange ramps.
 */
export const DENSITY_RAMP = {
  A: ["#0f4a96", "#1b64be", "#2370cd", "#338ced", "#6aabf1", "#9dc8f7"],
  B: ["#7a2d0b", "#a83e0e", "#c94f14", "#e76624", "#f18a59", "#f8b996"],
} as const;

function hexToRgb(hex: string): [number, number, number] {
  const n = Number.parseInt(hex.slice(1), 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}

/**
 * Colour (sRGB bytes) and opacity of a density value scaled to 0..1, shared by
 * the 3D surface and the 2D stand-in so both read the same.
 */
export function densityStyle(ramp: readonly string[], v: number): { rgb: [number, number, number]; alpha: number } {
  const t = Math.min(1, Math.max(0, v)) ** 0.8 * (ramp.length - 1);
  const i = Math.min(ramp.length - 2, Math.floor(t));
  const a = hexToRgb(ramp[i]);
  const b = hexToRgb(ramp[i + 1]);
  const w = t - i;
  return {
    rgb: [Math.round(a[0] + (b[0] - a[0]) * w), Math.round(a[1] + (b[1] - a[1]) * w), Math.round(a[2] + (b[2] - a[2]) * w)],
    alpha: Math.min(1, 0.15 + 0.85 * Math.min(1, Math.max(0, v)) ** 0.7) * 0.92,
  };
}
