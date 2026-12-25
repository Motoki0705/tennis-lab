/**
 * The form studio as plain data: one or two shots of a stroke, stood on the
 * same spot at the moment of the contact, and the lines that show one measure.
 *
 * The studio has the hitter's own axes: x to their right, y towards the net,
 * z up, in metres, with the ground under their hips as the origin. A figure
 * who plays with the other hand is mirrored, so a left-hander's forehand can
 * be laid over a right-hander's.
 */
import { FORM_MEASURES, formValue, type FormMeasureId, type FormShot, type FormStroke } from "@/lib/analysis/form";
import type { FormSet, FormStudy } from "@/lib/analysis/form-study";
import { STROKE_LABEL } from "@/lib/format";
import { JOINT } from "@/lib/motion/rig";

import type { FixedView, Vec3 } from "./camera";

/** The swing around the contact that is played, in seconds. */
export const SWING_SEC = { start: -1.2, end: 0.6 } as const;

export type FormViewId = "angle" | "side" | "behind" | "top";

/** Laid over each other, or next to each other. */
export type FormLayout = "over" | "beside";

export interface FormActor {
  key: "a" | "b";
  playerId: string;
  /** Who or which shots, as in the section. */
  label: string;
  shot: FormShot;
  mirrored: boolean;
  /** Where the balls of all measured shots of the set were met. */
  cloud: { shotId: string; at: Vec3 }[];
  /** Where the arrows of their hips' speed end on the floor. */
  arrows: Vec3[];
}

/** The measures of the ball at the contact; the others are read off the body, where the other balls would be in the way. */
const OF_BALL: readonly FormMeasureId[] = ["height", "front", "side"];
export const showsCloud = (measure: FormMeasureId) => OF_BALL.includes(measure);

export interface FormScene {
  id: string;
  title: string;
  /** Said when a figure is not shown as it was. */
  note: string | null;
  stroke: FormStroke;
  measure: FormMeasureId;
  /** The view the measure is seen best from. */
  view: FormViewId;
  /** The side the stroke is met on after mirroring: 1 the right. Of an overhead ball it is the racket's side. */
  contactSide: 1 | -1;
  actors: FormActor[];
}

const MEASURE_VIEW: Record<FormMeasureId, FormViewId> = { height: "angle", front: "side", side: "behind", speed: "angle", trunk: "angle", knee: "side" };

const FLOOR = 0.012;
/** Metres on the floor for one metre per second. */
const SPEED_M = 0.42;

const across = (mirrored: boolean, [x, y, z]: Vec3): Vec3 => [mirrored ? -x : x, y, z];
/** Where the arrow of a speed ends that starts under the hips. */
const arrowEnd = (mirrored: boolean, [vx, vy]: readonly [number, number]) => across(mirrored, [vx * SPEED_M, vy * SPEED_M, FLOOR]);

function actor(key: "a" | "b", set: FormSet, hand: FormSet["hand"]): FormActor {
  const mirrored = hand !== null && set.hand !== null && set.hand !== hand;
  return {
    key, playerId: set.playerId, label: set.label, shot: set.shown, mirrored,
    cloud: set.shots.flatMap(({ shotId, contact }) => (contact === null ? [] : [{ shotId, at: across(mirrored, contact.ball) }])),
    arrows: set.shots.flatMap(({ contact }) => (contact === null || contact.velocity === null ? [] : [arrowEnd(mirrored, contact.velocity)])),
  };
}

export function formScene({ stroke, target, a, b, measure }: FormStudy): FormScene {
  const actors = [actor("a", a, a.hand), ...(b === null ? [] : [actor("b", b, a.hand)])];
  const turned = actors.find(({ mirrored }) => mirrored);
  return {
    id: `form:${a.playerId}:${stroke}:${target?.id ?? "alone"}`,
    title: `${STROKE_LABEL[stroke]}の${FORM_MEASURES[measure].label}`,
    note: turned ? `${turned.label}は左右反転（利き手が逆のため）` : null,
    stroke, measure, view: MEASURE_VIEW[measure], contactSide: a.contactSide, actors,
  };
}

/** Degrees around the vertical, as `StageView`: 0 looks over the hitter's back towards the net. */
function azimuth(view: FormViewId, contactSide: 1 | -1): number {
  if (view === "side") return contactSide * 90;
  // From the side of the ball and a little from the net, so the chest and the ball are both seen.
  return view === "angle" ? contactSide * 128 : 0;
}

const SPREAD_M = 0.95;
/** Where each figure stands: over each other, or side by side as seen by the camera, the first one on the left. */
export function actorOffset(layout: FormLayout, view: FormViewId, contactSide: 1 | -1, key: "a" | "b"): readonly [x: number, y: number] {
  if (layout === "over") return [0, 0];
  const turn = (azimuth(view, contactSide) * Math.PI) / 180;
  const along = key === "a" ? -SPREAD_M : SPREAD_M;
  return [Math.cos(turn) * along, Math.sin(turn) * along];
}

/** How far towards the net the arrow on the floor reaches. */
export const NET_ARROW_M = 1.45;
/** How much of the body the picture holds, from the floor up, in metres: all of it, or the legs from nearer. */
const FIGURE_M = 1.95, LEGS_M = 1.35;

/** Where most of the points of a set are, on one axis, to a tenth of a metre: the camera rests while single shots change. */
function range(values: readonly number[]): [low: number, high: number] {
  const sorted = [...values].sort((a, b) => a - b);
  const at = (share: number) => Math.round(sorted[Math.round((sorted.length - 1) * share)] * 10) / 10;
  return [at(0.1), at(0.9)];
}

export function formView(scene: FormScene, view: FormViewId, layout: FormLayout): FixedView {
  const high = scene.measure === "knee" ? LEGS_M : FIGURE_M;
  const reach = 0.5;
  const subject = scene.actors.flatMap(({ key, cloud, arrows }): Vec3[] => {
    const [dx, dy] = actorOffset(layout, view, scene.contactSide, key);
    const body = Array.from({ length: 8 }, (_, i) => (i * Math.PI) / 4)
      .flatMap((turn) => [0, high].map((z): Vec3 => [dx + Math.cos(turn) * reach, dy + Math.sin(turn) * reach, z]));
    // What a measure points at away from the body: the balls, or the ends of the arrows.
    const aims = showsCloud(scene.measure) ? cloud.map(({ at }) => at) : scene.measure === "speed" ? arrows : [];
    if (aims.length === 0) return body;
    const [x, y, z] = [0, 1, 2].map((k) => range(aims.map((at) => at[k])));
    return [...body, ...x.flatMap((px) => y.flatMap((py) => [0, z[1] + 0.15].map((pz): Vec3 => [dx + px, dy + py, pz])))];
  });
  if (view === "top") return { azimuthDeg: 0, elevationDeg: 89.5, subject: [...subject, [0, NET_ARROW_M, 0]], fovDeg: 26 };
  return { azimuthDeg: azimuth(view, scene.contactSide), elevationDeg: view === "angle" ? 14 : 7, subject, fovDeg: 28 };
}

export interface StudioLine {
  points: Vec3[];
  /** The measured length itself, or a line that shows from where to where. */
  kind: "measure" | "guide";
}
export interface ActorMarks {
  lines: StudioLine[];
  label: { at: Vec3; text: string } | null;
}

const middle = (a: Vec3, b: Vec3): Vec3 => [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2, (a[2] + b[2]) / 2];
const toward = (a: Vec3, b: Vec3, k: number): Vec3 => [a[0] + (b[0] - a[0]) * k, a[1] + (b[1] - a[1]) * k, a[2] + (b[2] - a[2]) * k];

function arrow(from: Vec3, to: Vec3): StudioLine[] {
  const length = Math.hypot(to[0] - from[0], to[1] - from[1]);
  if (length < 0.03) return [];
  const [ux, uy] = [(to[0] - from[0]) / length, (to[1] - from[1]) / length];
  const head = Math.min(0.14, length * 0.6);
  const wing = (side: 1 | -1): Vec3 => [to[0] - ux * head - uy * side * head * 0.6, to[1] - uy * head + ux * side * head * 0.6, to[2]];
  return [{ kind: "measure", points: [from, to] }, { kind: "measure", points: [wing(1), to, wing(-1)] }];
}

/** The two figures' lines along the same way run beside each other, this far apart. */
const LANE_M = 0.045;

/**
 * The lines and the number of one measure on one figure. `joints` are the 22
 * joints at the contact in the studio (null while the motion is not read).
 * The number is always the measured value of the shot; the posture lines
 * follow the drawn body and only show where it is measured.
 */
export function actorMarks(measure: FormMeasureId, { key, shot, mirrored }: Pick<FormActor, "key" | "shot" | "mirrored">, joints: ArrayLike<number> | null): ActorMarks {
  const value = shot.values[measure];
  if (value === undefined) return { lines: [], label: null };
  const text = formValue(measure, value);
  if (measure === "trunk" || measure === "knee") {
    if (joints === null) return { lines: [], label: null };
    const at = (joint: number): Vec3 => [joints[joint * 3], joints[joint * 3 + 1], joints[joint * 3 + 2]];
    if (measure === "knee") {
      const legs = [[JOINT.leftHip, JOINT.leftKnee, JOINT.leftAnkle], [JOINT.rightHip, JOINT.rightKnee, JOINT.rightAnkle]].map((leg) => leg.map(at));
      const front = legs[0][1][1] > legs[1][1][1] ? legs[0] : legs[1];
      return { lines: legs.map((points): StudioLine => ({ kind: "measure", points })), label: { at: front[1], text } };
    }
    const hips = middle(at(JOINT.leftHip), at(JOINT.rightHip));
    const shoulders = middle(at(JOINT.leftShoulder), at(JOINT.rightShoulder));
    const length = Math.hypot(shoulders[0] - hips[0], shoulders[1] - hips[1], shoulders[2] - hips[2]);
    const up: Vec3 = [hips[0], hips[1], hips[2] + length * 1.35];
    const top = toward(hips, shoulders, 1.35);
    // Points between the vertical and the trunk, all at the same distance from the hips.
    const arc = Array.from({ length: 13 }, (_, i): Vec3 => {
      const chord = toward(up, top, i / 12);
      return toward(hips, chord, (length * 1.2) / Math.hypot(chord[0] - hips[0], chord[1] - hips[1], chord[2] - hips[2]));
    });
    return { lines: [{ kind: "guide", points: [hips, up] }, { kind: "measure", points: [hips, top] }, { kind: "measure", points: arc }], label: { at: top, text } };
  }
  if (shot.contact === null) return { lines: [], label: null };
  const [x, y, z] = across(mirrored, shot.contact.ball);
  const [origin, ahead, under, ball]: Vec3[] = [[0, 0, FLOOR], [0, y, FLOOR], [x, y, FLOOR], [x, y, z]];
  if (measure === "height") return { lines: [{ kind: "measure", points: [under, ball] }], label: { at: ball, text } };
  if (measure === "speed") {
    if (shot.contact.velocity === null) return { lines: [], label: null };
    const tip = arrowEnd(mirrored, shot.contact.velocity);
    return { lines: arrow(origin, tip), label: { at: tip, text } };
  }
  if (measure === "front") {
    const lane = (key === "a" ? 1 : -1) * Math.sign(x) * (LANE_M / 2);
    const [from, to]: Vec3[] = [[lane, 0, FLOOR], [lane, y, FLOOR]];
    return { lines: [{ kind: "measure", points: [from, to] }, { kind: "guide", points: [to, under] }, { kind: "guide", points: [under, ball] }], label: { at: middle(from, to), text } };
  }
  return { lines: [{ kind: "guide", points: [origin, ahead] }, { kind: "measure", points: [ahead, under] }, { kind: "guide", points: [under, ball] }], label: { at: middle(ahead, under), text } };
}
