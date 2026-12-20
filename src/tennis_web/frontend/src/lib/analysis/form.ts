/**
 * フォームの違い: the selected player's posture at contact (shot_pose.v1),
 * success against miss, per stroke.
 *
 * A group with enough measured shots (`definition.minDistributionShots` from
 * `definition.minDistributionPoints` points, the analytics rule) is drawn as
 * its middle half and median. A smaller group is drawn shot by shot, so a
 * reader never sees a spread made from two shots. A stroke where neither group
 * of a feature has enough shots draws no scale for it, and a stroke with no
 * scale at all shows its counts only. A reading line is written only from two
 * spreads whose medians differ by more than the feature's timing gate, the
 * change the measurement itself may show within the contact's timing
 * uncertainty.
 */
import {
  SHOT_POSE_FEATURES,
  SHOT_POSE_FORM_STROKES,
  type ShotPoseAnalysis,
  type ShotPoseFeature,
  type ShotPoseGroup,
  type ShotPoseMissKind,
} from "@/lib/contract/shot-pose";

export type FormStroke = (typeof SHOT_POSE_FORM_STROKES)[number];
/** Miss kinds of rally strokes; a serve fault never appears on these strokes. */
export const FORM_MISS_KINDS = ["net_error", "out_long", "out_wide", "out_both"] as const satisfies readonly ShotPoseMissKind[];
export type FormMissKind = (typeof FORM_MISS_KINDS)[number];

export const FORM_FEATURE_LABEL: Record<ShotPoseFeature, string> = { trunkLean: "体幹の傾き", kneeFlexion: "膝の曲がり" };

export interface FormBand {
  q1: number;
  median: number;
  q3: number;
  /** The shot nearest the median that has a pose. */
  exampleShotId: string | null;
}

/** A shot the section links to (the 3D comparison and the video drawer). */
export interface FormShot {
  shotId: string;
  pointId: string;
  /** The miss kind of a miss shot; null for a success shot. */
  kind: FormMissKind | null;
}

export interface FormDot extends FormShot {
  valueDeg: number;
}

/** A group on one scale: its spread, or its measured shots one by one. */
export type FormMarks = { kind: "band"; band: FormBand } | { kind: "dots"; dots: FormDot[] };

export interface FormFeature {
  success: FormMarks;
  miss: FormMarks;
}

export interface FormRow {
  stroke: FormStroke;
  /** Shots with a known result (the groups' shot counts). */
  successCount: number;
  missCount: number;
  /** Null where neither group of the feature has enough measured shots: no scale for it. */
  features: Record<ShotPoseFeature, FormFeature | null>;
  /** A plain tendency, only from two spreads that differ by more than the timing gate. */
  reading: string | null;
  /** The shots the 3D comparison starts from: the representative (nearest the median) success and miss. */
  compare: { success: FormShot | null; miss: FormShot | null };
}

export interface FormScale {
  min: number;
  max: number;
  ticks: number[];
}

export interface FormAnalysis {
  /** Strokes the player hit with a known result, in the strokes' order. */
  rows: FormRow[];
  /** One scale per feature, shared by every row. Null when no row draws the feature. */
  scales: Record<ShotPoseFeature, FormScale | null>;
  /** Where the comparison opens: the forehand if the player has one, else the stroke with the most misses. */
  defaultStroke: FormStroke | null;
  /** The player's shots of these strokes left out, for 「データについて」. */
  excluded: { resultUnknown: number; missing: Record<ShotPoseFeature, number> };
}

const PHRASE: Record<ShotPoseFeature, { more: string; less: string }> = {
  trunkLean: { more: "体幹の傾きが約{d}°大きい", less: "体幹の傾きが約{d}°小さい" },
  kneeFlexion: { more: "膝の曲がりが約{d}°深い", less: "膝の曲がりが約{d}°浅い" },
};

/**
 * The tendency line of a row: each feature whose two spreads' medians differ
 * by more than its gate, as "ミスのときは…傾向". The measure has no direction
 * (lean from vertical), so the line names how much, never which way.
 */
export function formReading(
  features: Record<ShotPoseFeature, FormFeature | null>,
  gates: Record<ShotPoseFeature, number>,
): string | null {
  const phrases = SHOT_POSE_FEATURES.flatMap((name) => {
    const feature = features[name];
    if (feature?.success.kind !== "band" || feature.miss.kind !== "band") return [];
    const difference = feature.miss.band.median - feature.success.band.median;
    if (!(Math.abs(difference) > gates[name])) return [];
    return [PHRASE[name][difference > 0 ? "more" : "less"].replace("{d}", String(Math.round(Math.abs(difference))))];
  });
  if (phrases.length === 0) return null;
  // Every phrase ends in an i-adjective; all but the last take its joining form (大きい → 大きく).
  const joined = phrases.map((phrase, i) => (i < phrases.length - 1 ? `${phrase.slice(0, -1)}く` : phrase)).join("、");
  return `ミスのときは${joined}傾向`;
}

/** The forehand when the player has a forehand row; otherwise the row with the most misses (the first on a tie). */
export function defaultFormStroke(rows: readonly Pick<FormRow, "stroke" | "missCount">[]): FormStroke | null {
  if (rows.some(({ stroke }) => stroke === "forehand")) return "forehand";
  let best: Pick<FormRow, "stroke" | "missCount"> | null = null;
  for (const row of rows) if (best === null || row.missCount > best.missCount) best = row;
  return best?.stroke ?? null;
}

const SCALE_STEP = 5;
const SCALE_MARGIN = 2;
const MIN_SPAN = 20;

/** A scale holding every value with a small margin, on multiples of 5°, at least 20° wide, within 0–180°. */
export function formScale(values: readonly number[]): FormScale | null {
  if (values.length === 0) return null;
  let min = Math.max(0, Math.floor((Math.min(...values) - SCALE_MARGIN) / SCALE_STEP) * SCALE_STEP);
  let max = Math.min(180, Math.ceil((Math.max(...values) + SCALE_MARGIN) / SCALE_STEP) * SCALE_STEP);
  while (max - min < MIN_SPAN) {
    if (max < 180) max += SCALE_STEP;
    if (max - min < MIN_SPAN && min > 0) min -= SCALE_STEP;
  }
  const step = max - min <= 40 ? 10 : max - min <= 80 ? 20 : 30;
  const ticks: number[] = [];
  for (let tick = Math.ceil(min / step) * step; tick <= max; tick += step) ticks.push(tick);
  return { min, max, ticks };
}

function marks(
  group: ShotPoseGroup | undefined,
  name: ShotPoseFeature,
  dots: () => FormDot[],
): FormMarks {
  const summary = group?.[name];
  if (summary?.distribution) {
    return { kind: "band", band: { ...summary.distribution, exampleShotId: summary.exampleShotId } };
  }
  return { kind: "dots", dots: dots() };
}

function isFormMissKind(kind: ShotPoseMissKind | null): kind is FormMissKind {
  return kind !== null && (FORM_MISS_KINDS as readonly string[]).includes(kind);
}

/** The player's form rows from the checked shot pose analysis of the match. */
export function formAnalysis(poses: Pick<ShotPoseAnalysis, "rows" | "groups" | "definition">, playerId: string): FormAnalysis {
  const own = poses.rows.filter((row) => row.playerId === playerId && (SHOT_POSE_FORM_STROKES as readonly (string | null)[]).includes(row.stroke));
  const gates: Record<ShotPoseFeature, number> = {
    trunkLean: poses.definition.timingGatesDeg.trunkLeanDeg,
    kneeFlexion: poses.definition.timingGatesDeg.kneeFlexionDeg,
  };
  const rows: FormRow[] = [];
  for (const stroke of SHOT_POSE_FORM_STROKES) {
    const group = (outcome: "success" | "miss") =>
      poses.groups.find((g) => g.playerId === playerId && g.stroke === stroke && g.outcome === outcome && g.missKind === null);
    const success = group("success");
    const miss = group("miss");
    if (!success && !miss) continue;
    const shots = own.filter((row) => row.stroke === stroke);
    const dots = (outcome: "success" | "miss", name: ShotPoseFeature) => () =>
      shots.flatMap((row): FormDot[] => {
        if (row.outcome.group !== outcome || row[name].valueDeg === null) return [];
        const kind = row.outcome.missKind;
        if (outcome === "miss" && !isFormMissKind(kind)) throw new Error(`Shot ${row.shotId} is a ${stroke} miss of kind ${kind}.`);
        return [{ shotId: row.shotId, pointId: row.pointId, valueDeg: row[name].valueDeg as number, kind: outcome === "miss" ? (kind as FormMissKind) : null }];
      });
    const features = Object.fromEntries(SHOT_POSE_FEATURES.map((name): [ShotPoseFeature, FormFeature | null] => {
      const both = [success?.[name].distribution ?? null, miss?.[name].distribution ?? null];
      if (both.every((distribution) => distribution === null)) return [name, null];
      return [name, { success: marks(success, name, dots("success", name)), miss: marks(miss, name, dots("miss", name)) }];
    })) as Record<ShotPoseFeature, FormFeature | null>;
    const example = (g: ShotPoseGroup | undefined): FormShot | null => {
      const shotId = g?.trunkLean.exampleShotId ?? g?.kneeFlexion.exampleShotId ?? null;
      if (shotId === null) return null;
      const row = shots.find((shot) => shot.shotId === shotId);
      if (!row) throw new Error(`The ${stroke} example ${shotId} of ${playerId} is not among the player's shots.`);
      const kind = row.outcome.missKind;
      if (row.outcome.group === "miss" && !isFormMissKind(kind)) throw new Error(`Shot ${row.shotId} is a ${stroke} miss of kind ${kind}.`);
      return { shotId, pointId: row.pointId, kind: row.outcome.group === "miss" ? (kind as FormMissKind) : null };
    };
    rows.push({
      stroke,
      successCount: success?.shotCount ?? 0,
      missCount: miss?.shotCount ?? 0,
      features,
      reading: formReading(features, gates),
      compare: { success: example(success), miss: example(miss) },
    });
  }
  const scales = Object.fromEntries(SHOT_POSE_FEATURES.map((name): [ShotPoseFeature, FormScale | null] => {
    const values = rows.flatMap((row) => {
      const feature = row.features[name];
      if (!feature) return [];
      return [feature.success, feature.miss].flatMap((m) => (m.kind === "band" ? [m.band.q1, m.band.median, m.band.q3] : m.dots.map((d) => d.valueDeg)));
    });
    return [name, formScale(values)];
  })) as Record<ShotPoseFeature, FormScale | null>;
  const known = own.filter((row) => row.outcome.group !== "held");
  return {
    rows,
    scales,
    defaultStroke: defaultFormStroke(rows),
    excluded: {
      resultUnknown: own.length - known.length,
      missing: Object.fromEntries(SHOT_POSE_FEATURES.map((name) => [name, known.filter((row) => row[name].valueDeg === null).length])) as Record<ShotPoseFeature, number>,
    },
  };
}
