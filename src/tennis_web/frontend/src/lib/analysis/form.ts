/**
 * フォーム: where the player met the ball and how they stood, shot by shot
 * (`contact_form.v1` and `shot_pose.v1`), and how two sets of shots differ.
 *
 * Only measures that two independent pairs of cameras agree on are used, per
 * stroke. A difference is put into words only when it is larger than the
 * measurement itself may differ and both sets have enough shots; below that
 * the values stand without a judgement. Both rules and their numbers come from
 * the study in `knowledge/runs/run-meiji-contact-form`.
 */
import type { ShotPoseRow } from "@/lib/contract/shot-pose";
import type { StrokeType } from "@/lib/contract/types";

/** The strokes whose form is compared, in display order. A volley of an unknown side is not one of them. */
export const FORM_STROKES = [
  "forehand", "backhand", "volley_forehand", "volley_backhand", "smash", "serve_overhead", "serve_underhand",
] as const satisfies readonly StrokeType[];
export type FormStroke = (typeof FORM_STROKES)[number];

export const FORM_MEASURE_IDS = ["height", "front", "side", "speed", "trunk", "knee"] as const;
export type FormMeasureId = (typeof FORM_MEASURE_IDS)[number];

export interface FormMeasure {
  label: string;
  /** What is measured, in a few words. */
  what: string;
  unit: "m" | "m/s" | "°";
  digits: 0 | 1 | 2;
  /** Said of a larger and of a smaller value; "{d}" is the difference. */
  more: string;
  less: string;
}

export const FORM_MEASURES: Record<FormMeasureId, FormMeasure> = {
  height: { label: "打点の高さ", what: "地面から球まで", unit: "m", digits: 2, more: "打点が約{d}高い", less: "打点が約{d}低い" },
  front: { label: "打点の前後", what: "腰から球まで、ネットへ向かって", unit: "m", digits: 2, more: "約{d}前で打つ", less: "約{d}後ろで打つ" },
  side: { label: "体からの遠さ", what: "腰から球まで、横に", unit: "m", digits: 2, more: "体から約{d}遠い", less: "体に約{d}近い" },
  speed: { label: "腰の速さ", what: "打つ瞬間に腰が動く速さ", unit: "m/s", digits: 1, more: "腰の動きが約{d}速い", less: "腰の動きが約{d}遅い" },
  trunk: { label: "体の傾き", what: "まっすぐ立つと0°", unit: "°", digits: 0, more: "体の傾きが約{d}大きい", less: "体の傾きが約{d}小さい" },
  knee: { label: "膝の曲がり", what: "脚を伸ばすと0°、両膝の平均", unit: "°", digits: 0, more: "膝の曲がりが約{d}深い", less: "膝の曲がりが約{d}浅い" },
};

const VOLLEY = { height: 0.1, front: 0.2, side: 0.1, speed: 0.6, trunk: 7, knee: 20 };
/**
 * The smallest difference that is not the cameras' own, by stroke. A measure
 * without a number is not shown for the stroke: the camera pairs disagreed.
 */
export const FORM_GATES: Record<FormStroke, Partial<Record<FormMeasureId, number>>> = {
  forehand: { height: 0.15, front: 0.15, side: 0.15, speed: 0.4, trunk: 5, knee: 20 },
  backhand: { height: 0.2, front: 0.2, side: 0.15, speed: 0.4, trunk: 5, knee: 20 },
  volley_forehand: VOLLEY,
  volley_backhand: VOLLEY,
  smash: { height: 0.1, front: 0.3, side: 0.2, speed: 1.2 },
  serve_overhead: { height: 0.05, front: 0.15, side: 0.15, knee: 10 },
  serve_underhand: { height: 0.1, front: 0.25, side: 0.15 },
};
/** A tendency needs this many measured shots on both sides. */
export const FORM_MIN_SHOTS = 5;

/**
 * The side a stroke is met on for a right-hander: 1 the right, -1 the left.
 * The ball of a serve and of a smash is overhead, a little to either side of
 * the hips, so those say nothing about the hand and are seen from the
 * racket's side.
 */
const STROKE_SIDE: Partial<Record<FormStroke, 1 | -1>> = { forehand: 1, volley_forehand: 1, backhand: -1, volley_backhand: -1 };

export function formMeasures(stroke: FormStroke): FormMeasureId[] {
  return FORM_MEASURE_IDS.filter((id) => FORM_GATES[stroke][id] !== undefined);
}

/** One measured shot. Its axes are the hitter's: x to their right, y towards the net, z up, from the ground under the hips. */
export interface FormShot {
  shotId: string;
  pointId: string;
  /** Null when the result is not known. */
  miss: boolean | null;
  values: Partial<Record<FormMeasureId, number>>;
  contact: {
    ball: [x: number, y: number, z: number];
    /** Where the hips were on the court (court metres). */
    hips: [x: number, y: number];
    /** How the hips moved over the ground, m/s; null for a serve. */
    velocity: [x: number, y: number] | null;
  } | null;
}

export interface FormGroup {
  stroke: FormStroke;
  /** Shots with at least one measured value. */
  shots: FormShot[];
  /** The side the stroke is met on: 1 the hitter's right, -1 the left. A left-hander's forehand is -1. */
  contactSide: 1 | -1;
}

export interface PlayerForm {
  /** The playing hand: 1 the right, -1 the left. Null when no forehand or backhand was measured. */
  hand: 1 | -1 | null;
  groups: FormGroup[];
  /** For 「データについて」: the player's shots of these strokes, and how many of them miss a part. */
  total: number;
  withoutContact: number;
  withoutPosture: number;
}

const round = (value: number, digits = 3) => Number(value.toFixed(digits));

function formShot(row: ShotPoseRow, stroke: FormStroke, miss: boolean | null): FormShot | null {
  const { contactForm: form } = row;
  const measured: Partial<Record<FormMeasureId, number | null>> = {
    height: form?.heightM, front: form?.frontM, side: form?.sideM, speed: form?.speedMps,
    trunk: row.trunkLean.valueDeg, knee: row.kneeFlexion.valueDeg,
  };
  const values: FormShot["values"] = {};
  for (const id of formMeasures(stroke)) {
    const value = measured[id];
    if (value !== null && value !== undefined) values[id] = round(value);
  }
  if (Object.keys(values).length === 0) return null;
  // The hitter faces the net, whichever end they stand on.
  const forward = form && form.hip[1] < 0 ? 1 : -1;
  return {
    shotId: row.shotId, pointId: row.pointId, miss, values,
    contact: form && {
      ball: [round((form.ball[0] - form.hip[0]) * forward), round((form.ball[1] - form.hip[1]) * forward), round(form.ball[2])],
      hips: [round(form.hip[0]), round(form.hip[1])],
      velocity: form.velocity && [round(form.velocity[0] * forward), round(form.velocity[1] * forward)],
    },
  };
}

/** The player's measured shots by stroke. `missOf` is the page's reading of each shot's result. */
export function playerForm(rows: readonly ShotPoseRow[], playerId: string, missOf: (shotId: string) => boolean | null): PlayerForm {
  const own = rows.filter((row) => row.playerId === playerId && (FORM_STROKES as readonly (string | null)[]).includes(row.stroke));
  const measured = FORM_STROKES.map((stroke) => ({ stroke, shots: own.filter((row) => row.stroke === stroke).flatMap((row) => formShot(row, stroke, missOf(row.shotId)) ?? []) }));
  // How far beside the body the balls were met, over all forehands and backhands: one misread stroke does not turn it.
  const beside = measured.reduce((sum, { stroke, shots }) => sum + shots.reduce((at, { contact }) => at + (contact?.ball[0] ?? 0), 0) * (STROKE_SIDE[stroke] ?? 0), 0);
  const hand = beside === 0 ? null : beside > 0 ? 1 : -1;
  return {
    hand,
    groups: measured.filter(({ shots }) => shots.length > 0)
      .map(({ stroke, shots }) => ({ stroke, shots, contactSide: (hand ?? 1) * (STROKE_SIDE[stroke] ?? 1) > 0 ? 1 : -1 })),
    total: own.length,
    withoutContact: own.filter(({ contactForm }) => contactForm === null).length,
    withoutPosture: own.filter(({ trunkLean, kneeFlexion }) => trunkLean.valueDeg === null || kneeFlexion.valueDeg === null).length,
  };
}

export function median(values: readonly number[]): number | null {
  if (values.length === 0) return null;
  const sorted = [...values].sort((a, b) => a - b);
  const middle = sorted.length >> 1;
  return sorted.length % 2 ? sorted[middle] : (sorted[middle - 1] + sorted[middle]) / 2;
}

const valuesOf = (shots: readonly FormShot[], id: FormMeasureId) => shots.flatMap(({ values }) => values[id] ?? []);

/**
 * How far a shot is from given values, each difference counted in the stroke's
 * gates. A value the shot lacks counts as a clear difference.
 */
function formDistance(stroke: FormStroke, shot: FormShot, to: Partial<Record<FormMeasureId, number | null>>): number {
  return formMeasures(stroke).reduce((sum, id) => {
    const [value, target] = [shot.values[id], to[id] ?? null];
    return target === null ? sum : sum + (value === undefined ? 2 : Math.abs(value - target) / FORM_GATES[stroke][id]!);
  }, 0);
}

/** The real shot that stands for a set: the one nearest to the medians of all measures. The first shot wins a tie. */
export function typicalForm(stroke: FormStroke, shots: readonly FormShot[]): FormShot | null {
  const middle = Object.fromEntries(formMeasures(stroke).map((id) => [id, median(valuesOf(shots, id))]));
  let best: { shot: FormShot; distance: number } | null = null;
  for (const shot of shots) {
    const distance = formDistance(stroke, shot, middle);
    if (best === null || distance < best.distance - 1e-9) best = { shot, distance };
  }
  return best?.shot ?? null;
}

/** The shot of a set most unlike a given one, among the shots with every measure of that one. */
export function unusualForm(stroke: FormStroke, shots: readonly FormShot[], from: FormShot): FormShot | null {
  const others = shots.filter(({ shotId }) => shotId !== from.shotId);
  const whole = others.filter(({ values }) => formMeasures(stroke).every((id) => from.values[id] === undefined || values[id] !== undefined));
  let best: { shot: FormShot; distance: number } | null = null;
  for (const shot of whole.length > 0 ? whole : others) {
    const distance = formDistance(stroke, shot, from.values);
    if (best === null || distance > best.distance + 1e-9) best = { shot, distance };
  }
  return best?.shot ?? null;
}

export interface FormComparison {
  id: FormMeasureId;
  a: { median: number | null; count: number };
  b: { median: number | null; count: number };
  /** Both sets have enough measured shots to tell a difference in this measure. */
  judged: boolean;
  /** How the first set differs from the second, in words; null when it does not, or when that cannot be told. */
  reading: string | null;
}

/** A value with its unit, e.g. "0.83 m", "1.7 m/s" or "15°". */
export function formValue(id: FormMeasureId, value: number): string {
  const { unit, digits } = FORM_MEASURES[id];
  // Rounded first: a value that is written as zero has no sign.
  return `${round(value, digits).toFixed(digits)}${unit === "°" ? "" : " "}${unit}`;
}

/** The words for a difference larger than the gate of the stroke, else null. */
export function formDifference(stroke: FormStroke, id: FormMeasureId, a: number, b: number): string | null {
  const gate = FORM_GATES[stroke][id];
  if (gate === undefined || round(Math.abs(a - b)) <= gate) return null;
  const { more, less, digits } = FORM_MEASURES[id];
  // The difference of the values as they are written beside it.
  return (a > b ? more : less).replace("{d}", formValue(id, Math.abs(round(a, digits) - round(b, digits))));
}

/** The measures of two sets of shots side by side, in the order of the stroke's measures. */
export function compareForms(stroke: FormStroke, a: readonly FormShot[], b: readonly FormShot[]): FormComparison[] {
  return formMeasures(stroke).map((id) => {
    const [left, right] = [valuesOf(a, id), valuesOf(b, id)];
    const [first, second] = [median(left), median(right)];
    const judged = left.length >= FORM_MIN_SHOTS && right.length >= FORM_MIN_SHOTS;
    return {
      id, a: { median: first, count: left.length }, b: { median: second, count: right.length }, judged,
      reading: judged ? formDifference(stroke, id, first!, second!) : null,
    };
  });
}

export interface FormScale {
  min: number;
  max: number;
  ticks: { value: number; text: string }[];
}

/** A scale that holds every value with a little room at its ends, and the round values on it. */
export function formScale(id: FormMeasureId, values: readonly number[]): FormScale | null {
  if (values.length === 0) return null;
  const [low, high] = [Math.min(...values), Math.max(...values)];
  const steps = FORM_MEASURES[id].unit === "°" ? [5, 10, 20, 50] : [0.1, 0.2, 0.5, 1, 2, 5];
  // A set of nearly equal values is not stretched over the whole width.
  const span = Math.max(high - low, steps[0] * 2);
  const middle = (low + high) / 2;
  const [min, max] = [middle - span * 0.54, middle + span * 0.54];
  const step = steps.find((size) => (max - min) / size <= 6) ?? steps[steps.length - 1];
  const first = Math.ceil(min / step - 1e-6);
  const ticks = Array.from({ length: Math.floor(max / step + 1e-6) - first + 1 }, (_, i) => round((first + i) * step));
  return { min: round(min), max: round(max), ticks: ticks.map((value) => ({ value, text: value.toFixed(step < 1 ? 1 : 0) })) };
}

/** Where the section opens: the forehand when enough of them were measured, else the stroke with the most measured shots. */
export function defaultFormStroke(groups: readonly FormGroup[]): FormStroke | null {
  if (groups.some(({ stroke, shots }) => stroke === "forehand" && shots.length >= FORM_MIN_SHOTS)) return "forehand";
  return groups.reduce<FormGroup | null>((best, group) => (best === null || group.shots.length > best.shots.length ? group : best), null)?.stroke ?? null;
}
