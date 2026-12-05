/**
 * Body pose as a joint skeleton (SMPL joint order). The parts draw joints and
 * bones only; no SMPL mesh or faces. Joint positions are court metres
 * (`coords.ts`).
 */
import type { SideId } from "@/lib/contract/types";

import { type CourtVec3, isFiniteVec3 } from "./coords";
import type { PointLink } from "./point-link";

/** SMPL joint names. The first 22 are the SMPL-H body joints used in tennis_scene. */
export const SMPL_JOINTS = [
  "pelvis",
  "left_hip",
  "right_hip",
  "spine1",
  "left_knee",
  "right_knee",
  "spine2",
  "left_ankle",
  "right_ankle",
  "spine3",
  "left_foot",
  "right_foot",
  "neck",
  "left_collar",
  "right_collar",
  "head",
  "left_shoulder",
  "right_shoulder",
  "left_elbow",
  "right_elbow",
  "left_wrist",
  "right_wrist",
  "left_hand",
  "right_hand",
] as const;

export type SmplJoint = (typeof SMPL_JOINTS)[number];

/** Parent of each joint in the SMPL kinematic tree (-1 for the root). */
export const SMPL_PARENTS: readonly number[] = [
  -1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 20, 21,
];

export const JOINT_INDEX = Object.fromEntries(SMPL_JOINTS.map((name, i) => [name, i])) as Record<SmplJoint, number>;

/** 22 body joints (SMPL-H body, GVHMR) or 24 (SMPL with hands). */
export type JointCount = 22 | 24;

export function jointCountOf(n: number): JointCount {
  if (n === 22 || n === 24) return n;
  throw new Error(`A pose needs 22 or 24 SMPL joints (got ${n})`);
}

export type LimbSide = "left" | "right" | "center";

export function limbSide(joint: number): LimbSide {
  const name = SMPL_JOINTS[joint];
  if (name.startsWith("left_")) return "left";
  if (name.startsWith("right_")) return "right";
  return "center";
}

/** Bones as [parent, child] index pairs for the given joint count. */
export function bones(count: JointCount): [number, number][] {
  const out: [number, number][] = [];
  for (let child = 1; child < count; child++) out.push([SMPL_PARENTS[child], child]);
  return out;
}

/** A pose at one time. `null` joints are missing (occluded or not estimated) and are not drawn. */
export interface PoseFrame {
  t: number;
  joints: readonly (CourtVec3 | null)[];
}

export interface PoseSequence {
  id: string;
  label: string;
  side: SideId;
  /** Colour group chosen by the caller, e.g. a miss and a success. */
  color: string;
  /** Frames in time order. Times are seconds, e.g. from the contact. */
  frames: readonly PoseFrame[];
  /** Ball positions over the same times, when known. */
  ball?: readonly { t: number; position: CourtVec3 }[];
  point: PointLink | null;
}

/** Frames further apart than this are a gap: no pose is drawn between them. */
export const MAX_POSE_GAP_SEC = 0.1;

export type PoseProblem = "no_frames" | "joint_count" | "mixed_joint_count" | "non_finite" | "time_not_increasing";

export function poseProblem(sequence: PoseSequence): PoseProblem | null {
  if (sequence.frames.length === 0) return "no_frames";
  const n = sequence.frames[0].joints.length;
  if (n !== 22 && n !== 24) return "joint_count";
  for (let i = 0; i < sequence.frames.length; i++) {
    const frame = sequence.frames[i];
    if (frame.joints.length !== n) return "mixed_joint_count";
    if (!Number.isFinite(frame.t)) return "non_finite";
    if (i > 0 && frame.t <= sequence.frames[i - 1].t) return "time_not_increasing";
    for (const joint of frame.joints) if (joint !== null && !isFiniteVec3(joint)) return "non_finite";
  }
  return null;
}

export const POSE_PROBLEM_LABEL: Record<PoseProblem, string> = {
  no_frames: "姿勢のフレームがない",
  joint_count: "関節の数が22・24でない",
  mixed_joint_count: "フレームごとに関節の数が違う",
  non_finite: "数値でない値がある",
  time_not_increasing: "時刻が増えていない",
};

export interface SampledPose {
  joints: (CourtVec3 | null)[];
  /** Joints with a position at this time. */
  present: number;
}

/**
 * The pose at time `t`, linear between the two neighbouring frames. A joint
 * missing in either frame stays missing; outside the sequence or across a gap
 * longer than `MAX_POSE_GAP_SEC` the result is `null`.
 */
export function samplePose(sequence: PoseSequence, t: number): SampledPose | null {
  const frames = sequence.frames;
  if (frames.length === 0 || t < frames[0].t || t > frames[frames.length - 1].t) return null;
  const hi = frames.findIndex((f) => f.t >= t);
  if (frames[hi].t === t) return fromFrame(frames[hi]);
  const lo = hi - 1;
  const a = frames[lo];
  const b = frames[hi];
  if (b.t - a.t > MAX_POSE_GAP_SEC) return null;
  const w = (t - a.t) / (b.t - a.t);
  const joints = a.joints.map((ja, i) => {
    const jb = b.joints[i];
    if (ja === null || jb === null) return null;
    return [ja[0] + (jb[0] - ja[0]) * w, ja[1] + (jb[1] - ja[1]) * w, ja[2] + (jb[2] - ja[2]) * w] as CourtVec3;
  });
  return { joints, present: joints.filter((j) => j !== null).length };
}

function fromFrame(frame: PoseFrame): SampledPose {
  const joints = [...frame.joints];
  return { joints, present: joints.filter((j) => j !== null).length };
}

/**
 * The ball position at `t`, linear between the two neighbouring samples.
 * `null` outside the samples or across a gap longer than `MAX_POSE_GAP_SEC`.
 */
export function sampleBall(sequence: PoseSequence, t: number): CourtVec3 | null {
  const ball = sequence.ball;
  if (!ball || ball.length === 0 || t < ball[0].t || t > ball[ball.length - 1].t) return null;
  const hi = ball.findIndex((b) => b.t >= t);
  if (ball[hi].t === t) return ball[hi].position;
  const a = ball[hi - 1];
  const b = ball[hi];
  if (b.t - a.t > MAX_POSE_GAP_SEC) return null;
  const w = (t - a.t) / (b.t - a.t);
  const [pa, pb] = [a.position, b.position];
  return [pa[0] + (pb[0] - pa[0]) * w, pa[1] + (pb[1] - pa[1]) * w, pa[2] + (pb[2] - pa[2]) * w];
}

/** The time range covered by all sequences together. */
export function timeRange(sequences: readonly PoseSequence[]): { start: number; end: number } | null {
  let start = Infinity;
  let end = -Infinity;
  for (const s of sequences) {
    if (s.frames.length === 0) continue;
    start = Math.min(start, s.frames[0].t);
    end = Math.max(end, s.frames[s.frames.length - 1].t);
  }
  return Number.isFinite(start) ? { start, end } : null;
}
