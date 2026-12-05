/**
 * Synthetic forehand swings as joint skeletons (COCO17, or SMPL 24), built
 * with simple forward kinematics (segment lengths of an adult, keyframed
 * angles). A "late" swing
 * rotates later and bends the knees less, so a miss and a success can be
 * compared. Nothing here comes from a real player.
 */
import type { CourtSide } from "@/lib/viz3d/side";

import type { CourtVec3 } from "../coords";
import type { PointLink } from "../point-link";
import { jointIndex, type PoseFrame, type PoseSequence, SKELETONS, type SkeletonKind, SMPL_JOINTS } from "../skeleton";
import { simulateFlight } from "./flight";

type V = [number, number, number];

const add = (a: V, b: V): V => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const sub = (a: V, b: V): V => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const mul = (a: V, s: number): V => [a[0] * s, a[1] * s, a[2] * s];
const dot = (a: V, b: V) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const len = (a: V) => Math.hypot(a[0], a[1], a[2]);
const norm = (a: V): V => mul(a, 1 / (len(a) || 1));
const UP: V = [0, 0, 1];
const DEG = Math.PI / 180;

/** Forward and right on the ground for a heading; heading 0 faces +y (pair A towards the net). */
function heading(psi: number): { f: V; r: V } {
  return { f: [Math.sin(psi), Math.cos(psi), 0], r: [Math.cos(psi), -Math.sin(psi), 0] };
}

/** Direction from azimuth (from forward towards right) and elevation, in a body frame. */
function direction(frame: { f: V; r: V; u: V }, az: number, el: number): V {
  const h = Math.cos(el * DEG);
  return norm(add(add(mul(frame.r, h * Math.sin(az * DEG)), mul(frame.f, h * Math.cos(az * DEG))), mul(frame.u, Math.sin(el * DEG))));
}

type Key = { t: number; v: number };

/** Keyframed value with smoothstep easing between keys; constant outside. */
function track(keys: Key[], t: number): number {
  if (t <= keys[0].t) return keys[0].v;
  for (let i = 1; i < keys.length; i++) {
    if (t <= keys[i].t) {
      const a = keys[i - 1];
      const b = keys[i];
      const w = (t - a.t) / (b.t - a.t);
      const s = w * w * (3 - 2 * w);
      return a.v + (b.v - a.v) * s;
    }
  }
  return keys[keys.length - 1].v;
}

const keys = (pairs: [number, number][], shift = 0): Key[] => pairs.map(([t, v]) => ({ t: t + shift, v }));

/** Two-bone leg: the knee bends towards `forward`. */
function knee(hip: V, ankle: V, forward: V, thigh = 0.42, shin = 0.42): V {
  const axis = sub(ankle, hip);
  const d = len(axis);
  const mid = add(hip, mul(axis, thigh / (thigh + shin)));
  if (d >= thigh + shin) return mid;
  const a = norm(axis);
  const bend = norm(sub(forward, mul(a, dot(forward, a))));
  const along = (d * d + thigh * thigh - shin * shin) / (2 * d);
  const off = Math.sqrt(Math.max(0, thigh * thigh - along * along));
  return add(add(hip, mul(a, along)), mul(bend, off));
}

export interface SwingSpec {
  id: string;
  label: string;
  side: CourtSide;
  color: string;
  /** Ground position of the player at the start. */
  at: { x: number; y: number };
  /** Seconds the forward swing starts late (0 for a well-timed swing). */
  lateSec: number;
  /** Knee bend at the loading moment, 0..1. */
  kneeLoad: number;
  /** The shot ends in the net. */
  miss: boolean;
  point: PointLink | null;
  skeleton: Exclude<SkeletonKind, "smpl22">;
  /** Frames per second (30 by default); times are rounded to the millisecond, as a backend may give them. */
  fps?: number;
  /** The annotated contact span, seconds (shown on the time slider). */
  contactWindow: { start: number; end: number } | null;
  qualityNotes?: readonly string[];
}

const JOINT_INDEX = Object.fromEntries(SMPL_JOINTS.map((name, i) => [name, i])) as Record<(typeof SMPL_JOINTS)[number], number>;

/** COCO17 from the SMPL joints of the same pose; the face joints sit around the head, facing `forward`. */
function toCoco(j: readonly V[], forward: V, right: V): V[] {
  const head = j[JOINT_INDEX.head];
  const face = (f: number, r: number, u: number): V => add(add(add(head, mul(forward, f)), mul(right, r)), [0, 0, u]);
  const byName: Record<string, V> = {
    nose: face(0.1, 0, -0.01),
    left_eye: face(0.08, -0.035, 0.025),
    right_eye: face(0.08, 0.035, 0.025),
    left_ear: face(0, -0.075, 0.01),
    right_ear: face(0, 0.075, 0.01),
  };
  return SKELETONS.coco17.joints.map((name) => byName[name] ?? j[JOINT_INDEX[name as (typeof SMPL_JOINTS)[number]]]);
}

const DEFAULT_FPS = 30;
const START = -0.6;
const END = 0.45;

export function syntheticSwing(spec: SwingSpec): PoseSequence {
  const FPS = spec.fps ?? DEFAULT_FPS;
  const psi0 = spec.side === "A" ? 0 : Math.PI;
  const late = spec.lateSec;
  const trunkYaw = keys([[-0.6, 20], [-0.35, 75], [-0.12, 70], [0, -5], [0.3, -40]], late);
  const upperAz = keys([[-0.6, 60], [-0.35, 130], [-0.12, 125], [0, 35], [0.3, -80]], late);
  const upperEl = keys([[-0.6, -40], [-0.35, -5], [-0.12, -15], [0, -20], [0.3, 35]], late);
  const foreAz = keys([[-0.6, -10], [-0.35, -30], [0, -10], [0.3, -40]], late);
  const foreEl = keys([[-0.6, 30], [-0.35, 20], [0, 0], [0.3, 30]], late);
  const leadAz = keys([[-0.6, -40], [-0.35, -10], [0, -100], [0.3, -60]], late);
  const leadEl = keys([[-0.6, -50], [-0.35, 10], [0, -30], [0.3, -20]], late);
  const kneeFlex = keys([[-0.6, 0.2], [-0.15, spec.kneeLoad], [0.05, spec.kneeLoad * 0.4], [0.45, 0.15]]);
  const step = keys([[-0.6, 0], [-0.15, 0.28], [0.45, 0.32]]);
  const shift = keys([[-0.6, 0], [0, 0.12], [0.45, 0.2]]);

  const base = heading(psi0);
  const root: V = [spec.at.x, spec.at.y, 0];
  const rightFoot = add(add(root, mul(base.r, 0.3)), mul(base.f, -0.05));

  /** The SMPL joints of the pose at `t`, with the trunk's forward and right. */
  const body = (t: number): { j: V[]; forward: V; right: V } => {
    const flex = track(kneeFlex, t);
    const ground = add(root, mul(base.f, track(shift, t)));
    const pelvis = add(ground, [0, 0, 0.93 - 0.2 * flex]);
    const trunk = track(trunkYaw, t) * DEG;
    const hipFrame = heading(psi0 + trunk * 0.5);
    const trunkHeading = heading(psi0 + trunk);
    const lean = 12 * DEG;
    const trunkFrame = { ...trunkHeading, u: norm(add(mul(UP, Math.cos(lean)), mul(trunkHeading.f, Math.sin(lean)))) };
    const leftFoot = add(add(root, mul(base.r, -0.3)), mul(base.f, 0.15 + track(step, t)));

    const j: V[] = new Array(24);
    j[JOINT_INDEX.pelvis] = pelvis;
    j[JOINT_INDEX.left_hip] = add(add(pelvis, mul(hipFrame.r, -0.09)), [0, 0, -0.08]);
    j[JOINT_INDEX.right_hip] = add(add(pelvis, mul(hipFrame.r, 0.09)), [0, 0, -0.08]);
    const leftAnkle = add(leftFoot, [0, 0, 0.08]);
    const rightAnkle = add(rightFoot, [0, 0, 0.08]);
    j[JOINT_INDEX.left_knee] = knee(j[JOINT_INDEX.left_hip], leftAnkle, hipFrame.f);
    j[JOINT_INDEX.right_knee] = knee(j[JOINT_INDEX.right_hip], rightAnkle, hipFrame.f);
    j[JOINT_INDEX.left_ankle] = leftAnkle;
    j[JOINT_INDEX.right_ankle] = rightAnkle;
    j[JOINT_INDEX.left_foot] = add(add(leftAnkle, mul(base.f, 0.13)), [0, 0, -0.06]);
    j[JOINT_INDEX.right_foot] = add(add(rightAnkle, mul(hipFrame.f, 0.13)), [0, 0, -0.06]);
    const u = trunkFrame.u;
    j[JOINT_INDEX.spine1] = add(pelvis, [0, 0, 0.11]);
    j[JOINT_INDEX.spine2] = add(j[JOINT_INDEX.spine1], mul(u, 0.13));
    j[JOINT_INDEX.spine3] = add(j[JOINT_INDEX.spine2], mul(u, 0.06));
    j[JOINT_INDEX.neck] = add(j[JOINT_INDEX.spine3], mul(u, 0.21));
    j[JOINT_INDEX.head] = add(add(j[JOINT_INDEX.neck], mul(u, 0.13)), mul(trunkFrame.f, 0.03));
    const collarBase = add(j[JOINT_INDEX.spine3], mul(u, 0.11));
    j[JOINT_INDEX.left_collar] = add(collarBase, mul(trunkFrame.r, -0.07));
    j[JOINT_INDEX.right_collar] = add(collarBase, mul(trunkFrame.r, 0.07));
    j[JOINT_INDEX.left_shoulder] = add(add(j[JOINT_INDEX.left_collar], mul(trunkFrame.r, -0.12)), mul(u, 0.02));
    j[JOINT_INDEX.right_shoulder] = add(add(j[JOINT_INDEX.right_collar], mul(trunkFrame.r, 0.12)), mul(u, 0.02));

    const racketUpper = direction(trunkFrame, track(upperAz, t), track(upperEl, t));
    const racketFore = direction(trunkFrame, track(upperAz, t) + track(foreAz, t), track(upperEl, t) + track(foreEl, t));
    j[JOINT_INDEX.right_elbow] = add(j[JOINT_INDEX.right_shoulder], mul(racketUpper, 0.28));
    j[JOINT_INDEX.right_wrist] = add(j[JOINT_INDEX.right_elbow], mul(racketFore, 0.25));
    j[JOINT_INDEX.right_hand] = add(j[JOINT_INDEX.right_wrist], mul(racketFore, 0.08));
    const leadUpper = direction(trunkFrame, track(leadAz, t), track(leadEl, t));
    const leadFore = direction(trunkFrame, track(leadAz, t) - 20, track(leadEl, t) + 15);
    j[JOINT_INDEX.left_elbow] = add(j[JOINT_INDEX.left_shoulder], mul(leadUpper, 0.28));
    j[JOINT_INDEX.left_wrist] = add(j[JOINT_INDEX.left_elbow], mul(leadFore, 0.25));
    j[JOINT_INDEX.left_hand] = add(j[JOINT_INDEX.left_wrist], mul(leadFore, 0.08));
    return { j, forward: trunkFrame.f, right: trunkFrame.r };
  };
  const pose = (t: number): CourtVec3[] => {
    const b = body(t);
    const out = spec.skeleton === "coco17" ? toCoco(b.j, b.forward, b.right) : b.j;
    return out.map((v) => [round(v[0]), round(v[1]), round(v[2])] as const);
  };

  const frames: PoseFrame[] = [];
  for (let i = 0; START + i / FPS <= END + 1e-9; i++) {
    const t = Math.round((START + i / FPS) * 1000) / 1000;
    frames.push({ t, joints: pose(t) });
  }

  // The ball meets the racket ~0.55 m beyond the hand at t = 0.
  // From the SMPL hand (COCO17 has none), so both skeletons get the same ball.
  const at0 = body(0).j;
  const hand = at0[JOINT_INDEX.right_hand];
  const wrist = at0[JOINT_INDEX.right_wrist];
  const contact = add(hand, mul(norm(sub(hand, wrist)), 0.55));
  const end = spec.side === "A" ? 1 : -1;
  const incoming = simulateFlight({
    from: [contact[0] - 1.5, end * 9, 1.2],
    to: { x: contact[0], y: contact[1], z: contact[2] },
    speedKmh: 70,
    hz: FPS,
  });
  const offset = incoming[incoming.length - 1][0];
  const outgoing = simulateFlight({
    from: contact,
    to: spec.miss ? { x: contact[0] * 0.4, y: 0, z: 0.55 } : { x: -contact[0] * 0.6 - 2, y: end * 9.5 },
    speedKmh: 95,
    spin: 0.3,
    clearNet: !spec.miss,
    hz: FPS,
  });
  const flight = [
    ...incoming.map((s) => ({ t: s[0] - offset, p: [s[1], s[2], s[3]] as V })).filter((b) => b.t < 0),
    ...outgoing.map((s) => ({ t: s[0], p: [s[1], s[2], s[3]] as V })),
  ];
  // One ball per frame, read off the flight at the frame's time; none before the incoming flight starts or after the outgoing one ends.
  const ball = frames.map(({ t }) => {
    const hi = flight.findIndex((b) => b.t >= t);
    if (hi < 0 || (hi === 0 && flight[0].t > t)) return null;
    const b = flight[hi];
    const a = hi === 0 ? b : flight[hi - 1];
    const w = b.t === a.t ? 0 : (t - a.t) / (b.t - a.t);
    const v = add(a.p, mul(sub(b.p, a.p), w));
    return [round(v[0]), round(v[1]), round(v[2])] as const;
  });

  return {
    id: spec.id,
    label: spec.label,
    side: spec.side,
    color: spec.color,
    skeleton: spec.skeleton,
    fps: FPS,
    frames,
    contactWindow: spec.contactWindow,
    qualityNotes: spec.qualityNotes ?? [],
    ball,
    point: spec.point,
  };
}

function round(v: number) {
  return Math.round(v * 1000) / 1000;
}

/** Drops the named joints for a span of frames, as an occluded limb would. */
export function withOccludedJoints(sequence: PoseSequence, names: readonly string[], from: number, to: number): PoseSequence {
  const hidden = new Set(names.map((name) => jointIndex(sequence.skeleton, name)));
  return {
    ...sequence,
    frames: sequence.frames.map((f) =>
      f.t >= from && f.t <= to ? { t: f.t, joints: f.joints.map((j, i) => (hidden.has(i) ? null : j)) } : f,
    ),
  };
}

/**
 * The listed frames (by index) keep only the named joints, none for a lost
 * frame, and no ball: the player dropped out of view, but for a joint seen
 * in one frame.
 */
export function withLostFrames(sequence: PoseSequence, frames: Readonly<Record<number, readonly string[]>>): PoseSequence {
  const keep = new Map(Object.entries(frames).map(([i, names]) => [Number(i), new Set(names.map((name) => jointIndex(sequence.skeleton, name)))]));
  for (const i of keep.keys()) if (!(Number.isInteger(i) && i >= 0 && i < sequence.frames.length)) throw new Error(`Sequence ${sequence.id} has no frame ${i}`);
  return {
    ...sequence,
    frames: sequence.frames.map((f, i) => {
      const kept = keep.get(i);
      return kept ? { t: f.t, joints: f.joints.map((j, k) => (kept.has(k) ? j : null)) } : f;
    }),
    ball: sequence.ball && sequence.ball.map((p, i) => (keep.has(i) ? null : p)),
  };
}

/** Marks the ball missing in the frames of a span, as a lost track would. */
export function withBallGap(sequence: PoseSequence, from: number, to: number): PoseSequence {
  const ball = sequence.ball;
  if (!ball) throw new Error(`Sequence ${sequence.id} has no ball to drop`);
  return { ...sequence, ball: ball.map((p, i) => (sequence.frames[i].t >= from && sequence.frames[i].t <= to ? null : p)) };
}
