/**
 * Body pose as a joint skeleton. The parts draw joints and bones only (no
 * mesh). Joint positions are court metres (`coords.ts`), times are seconds from
 * the contact (t = 0).
 *
 * COCO17 is the format of the shot pose research (#3612: triangulated COCO17,
 * contact at 0, quality reasons); SMPL's 22 or 24 joints are accepted as well.
 */
import { type CourtVec3, isFiniteVec3 } from "./coords";
import type { PanelView } from "./panels";
import type { PointLink } from "./point-link";
import type { CourtSide } from "./side";
import type { ViewFocus } from "./view";

export const COCO17_JOINTS = [
  "nose",
  "left_eye",
  "right_eye",
  "left_ear",
  "right_ear",
  "left_shoulder",
  "right_shoulder",
  "left_elbow",
  "right_elbow",
  "left_wrist",
  "right_wrist",
  "left_hip",
  "right_hip",
  "left_knee",
  "right_knee",
  "left_ankle",
  "right_ankle",
] as const;

/** SMPL joint names. The first 22 are the SMPL-H body joints of `src/utils/schema/player.py`. */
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

/** Parent of each joint in the SMPL kinematic tree (-1 for the root). */
export const SMPL_PARENTS: readonly number[] = [
  -1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 20, 21,
];

export type SkeletonKind = "coco17" | "smpl22" | "smpl24";

export interface SkeletonDef {
  kind: SkeletonKind;
  joints: readonly string[];
  /** Bones drawn as limbs, [from, to]. */
  bones: readonly (readonly [number, number])[];
  /** Joints whose mean is drawn as the head (the face joints of COCO17). */
  head: readonly number[];
  /** Left and right hip: their midpoint anchors and aligns the figures. */
  hips: readonly [number, number];
}

const indexIn = (joints: readonly string[]) => (name: string) => {
  const i = joints.indexOf(name);
  if (i < 0) throw new Error(`Unknown joint ${name}`);
  return i;
};

const coco = indexIn(COCO17_JOINTS);
const smpl = indexIn(SMPL_JOINTS);

const COCO17_BONES: [string, string][] = [
  ["left_shoulder", "right_shoulder"],
  ["left_shoulder", "left_elbow"],
  ["left_elbow", "left_wrist"],
  ["right_shoulder", "right_elbow"],
  ["right_elbow", "right_wrist"],
  ["left_shoulder", "left_hip"],
  ["right_shoulder", "right_hip"],
  ["left_hip", "right_hip"],
  ["left_hip", "left_knee"],
  ["left_knee", "left_ankle"],
  ["right_hip", "right_knee"],
  ["right_knee", "right_ankle"],
];

function smplDef(kind: "smpl22" | "smpl24", count: 22 | 24): SkeletonDef {
  const bones: [number, number][] = [];
  // The neck-to-head bone is left out: the head is drawn as a sphere there.
  for (let child = 1; child < count; child++) if (child !== smpl("head")) bones.push([SMPL_PARENTS[child], child]);
  return { kind, joints: SMPL_JOINTS.slice(0, count), bones, head: [smpl("head")], hips: [smpl("left_hip"), smpl("right_hip")] };
}

export const SKELETONS: Record<SkeletonKind, SkeletonDef> = {
  coco17: {
    kind: "coco17",
    joints: COCO17_JOINTS,
    bones: COCO17_BONES.map(([a, b]) => [coco(a), coco(b)] as const),
    head: ["nose", "left_eye", "right_eye", "left_ear", "right_ear"].map(coco),
    hips: [coco("left_hip"), coco("right_hip")],
  },
  smpl22: smplDef("smpl22", 22),
  smpl24: smplDef("smpl24", 24),
};

/** Joint index by name for a skeleton (throws on an unknown name). */
export function jointIndex(kind: SkeletonKind, name: string): number {
  return indexIn(SKELETONS[kind].joints)(name);
}

export type LimbSide = "left" | "right" | "center";

export function limbSide(def: SkeletonDef, joint: number): LimbSide {
  const name = def.joints[joint];
  if (name.startsWith("left_")) return "left";
  if (name.startsWith("right_")) return "right";
  return "center";
}

/** A pose at one time. `null` joints are missing (not observed or withheld) and are not drawn. */
export interface PoseFrame {
  t: number;
  joints: readonly (CourtVec3 | null)[];
}

export interface PoseSequence {
  id: string;
  label: string;
  side: CourtSide;
  /** Colour group chosen by the caller, e.g. a miss and a success. */
  color: string;
  skeleton: SkeletonKind;
  /** Frames in time order; seconds from the contact. */
  frames: readonly PoseFrame[];
  /**
   * The span the contact may be in (the annotation's width, seconds), shown
   * on the time slider. `null` when the backend gives none.
   */
  contactWindow: { start: number; end: number } | null;
  /** Why joints or values are withheld, as the backend reports them. Shown as given. */
  qualityNotes: readonly string[];
  /** Ball positions over the same times, when known. */
  ball?: readonly { t: number; position: CourtVec3 }[];
  point: PointLink | null;
}

/** Frames (or ball samples) further apart than this are a gap: nothing is drawn across it. */
export const MAX_POSE_GAP_SEC = 0.1;
/** Most frames, and most ball samples, of one sequence (30 s at 30 fps). */
export const MAX_POSE_FRAMES = 900;
/** Most sequences compared at once, and most fixed-time ghosts per figure. */
export const MAX_POSE_SEQUENCES = 4;
export const MAX_GHOST_TIMES = 3;

export type PoseProblem =
  | "no_frames"
  | "joint_count"
  | "non_finite"
  | "time_not_increasing"
  | "too_many_frames"
  | "bad_contact_window"
  | "ball_time_not_increasing"
  | "no_hips";

export const POSE_PROBLEM_LABEL: Record<PoseProblem, string> = {
  no_frames: "姿勢のフレームがない",
  joint_count: "関節の数が骨格の定義と違う",
  non_finite: "数値でない値がある",
  time_not_increasing: "時刻が増えていない",
  too_many_frames: `フレームかボールの点が多すぎる（${MAX_POSE_FRAMES}を超える）`,
  bad_contact_window: "打点の時刻幅が正しくない",
  ball_time_not_increasing: "ボールの時刻が増えていない",
  no_hips: "両腰がそろったフレームがない（位置を決められない）",
};

export function poseProblem(sequence: PoseSequence): PoseProblem | null {
  const def = SKELETONS[sequence.skeleton];
  if (sequence.frames.length === 0) return "no_frames";
  const ball = sequence.ball ?? [];
  if (sequence.frames.length > MAX_POSE_FRAMES || ball.length > MAX_POSE_FRAMES) return "too_many_frames";
  for (let i = 0; i < sequence.frames.length; i++) {
    const frame = sequence.frames[i];
    if (frame.joints.length !== def.joints.length) return "joint_count";
    if (!Number.isFinite(frame.t)) return "non_finite";
    if (i > 0 && frame.t <= sequence.frames[i - 1].t) return "time_not_increasing";
    for (const joint of frame.joints) if (joint !== null && !isFiniteVec3(joint)) return "non_finite";
  }
  for (let i = 0; i < ball.length; i++) {
    if (!Number.isFinite(ball[i].t) || !isFiniteVec3(ball[i].position)) return "non_finite";
    if (i > 0 && ball[i].t <= ball[i - 1].t) return "ball_time_not_increasing";
  }
  const w = sequence.contactWindow;
  if (w && !(Number.isFinite(w.start) && Number.isFinite(w.end) && w.start <= w.end)) return "bad_contact_window";
  if (anchorOf(sequence) === null) return "no_hips";
  return null;
}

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
  const a = frames[hi - 1];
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

/**
 * The ball's path up to `t` as continuous runs: a new run starts after a gap
 * longer than `MAX_POSE_GAP_SEC` (the rule of `sampleBall`), and the last run
 * ends at the ball's position at `t` when there is one. Runs with fewer than
 * two points have nothing to draw and are left out.
 */
export function ballTrail(sequence: PoseSequence, t: number): CourtVec3[][] {
  const runs: CourtVec3[][] = [];
  let run: CourtVec3[] = [];
  let lastT = -Infinity;
  for (const b of sequence.ball ?? []) {
    if (b.t > t) break;
    if (b.t - lastT > MAX_POSE_GAP_SEC && run.length > 0) {
      runs.push(run);
      run = [];
    }
    run.push(b.position);
    lastT = b.t;
  }
  const now = sampleBall(sequence, t);
  if (now && lastT < t && t - lastT <= MAX_POSE_GAP_SEC) run.push(now);
  runs.push(run);
  return runs.filter((r) => r.length >= 2);
}

/** The midpoint of the hips, or `null` when either hip is missing. */
export function hipCenter(def: SkeletonDef, joints: readonly (CourtVec3 | null)[]): CourtVec3 | null {
  const l = joints[def.hips[0]];
  const r = joints[def.hips[1]];
  return l && r ? [(l[0] + r[0]) / 2, (l[1] + r[1]) / 2, (l[2] + r[2]) / 2] : null;
}

/** The head position: the mean of the head joints present. */
export function headCenter(def: SkeletonDef, joints: readonly (CourtVec3 | null)[]): CourtVec3 | null {
  const present = def.head.map((i) => joints[i]).filter((j): j is CourtVec3 => j !== null && j !== undefined);
  if (present.length === 0) return null;
  const sum = present.reduce<[number, number, number]>((s, j) => [s[0] + j[0], s[1] + j[1], s[2] + j[2]], [0, 0, 0]);
  return [sum[0] / present.length, sum[1] / present.length, sum[2] / present.length];
}

/**
 * Where a sequence stands: the hip midpoint on the ground in the frame closest
 * to the contact (t = 0) that has both hips. `null` when no frame has them.
 */
export function anchorOf(sequence: PoseSequence): CourtVec3 | null {
  const def = SKELETONS[sequence.skeleton];
  let best: CourtVec3 | null = null;
  let bestDt = Infinity;
  for (const f of sequence.frames) {
    if (f.joints.length !== def.joints.length) return null;
    const c = hipCenter(def, f.joints);
    if (c && Math.abs(f.t) < bestDt) {
      best = [c[0], c[1], 0];
      bestDt = Math.abs(f.t);
    }
  }
  return best;
}

/**
 * The sequence moved so its hip midpoint (`anchorOf`) stands on the
 * reference's, and turned half a circle about the vertical when it plays from
 * the other end, so both face the same way. Left and right keep their meaning.
 */
export function alignTo(sequence: PoseSequence, reference: PoseSequence): PoseSequence {
  const from = anchorOf(sequence);
  const to = anchorOf(reference);
  if (!from || !to) throw new Error("Both sequences need an anchor (check poseProblem first)");
  const turn = sequence.side !== reference.side;
  const move = (p: CourtVec3): CourtVec3 => {
    const dx = p[0] - from[0];
    const dy = p[1] - from[1];
    return turn ? [to[0] - dx, to[1] - dy, p[2]] : [to[0] + dx, to[1] + dy, p[2]];
  };
  return {
    ...sequence,
    frames: sequence.frames.map((f) => ({ t: f.t, joints: f.joints.map((j) => (j ? move(j) : null)) })),
    ball: sequence.ball?.map((b) => ({ t: b.t, position: move(b.position) })),
  };
}

export type PoseArrangement = "panels" | "overlay";

export interface PoseLayout {
  /** What the camera keeps in view: every valid joint of every frame, as each panel sees it. */
  focus: ViewFocus;
  /** Panels in order; side-by-side panels after the first say where their camera stands. */
  panels: { key: string; sequences: PoseSequence[]; view: PanelView | null }[];
}

/** Room kept around the joints in the default view (metres): sideways, and above the highest joint. */
const FOCUS_MARGIN_M = 0.5;
const FOCUS_HEADROOM_M = 0.25;

/**
 * The box holding every joint of every frame of the sequences, as the shared
 * camera sees them: each one moved onto the first one's hips and end
 * (`alignTo`; side-by-side panels move their camera the same way). From the
 * ground up, with a margin, so a raised arm or a step stays in view.
 */
export function poseFocus(sequences: readonly PoseSequence[]): ViewFocus {
  if (sequences.length === 0) throw new Error("poseFocus needs at least one sequence");
  const min: [number, number, number] = [Infinity, Infinity, 0];
  const max: [number, number, number] = [-Infinity, -Infinity, -Infinity];
  for (const [i, s] of sequences.entries()) {
    const aligned = i === 0 ? s : alignTo(s, sequences[0]);
    for (const f of aligned.frames)
      for (const j of f.joints) {
        if (!j) continue;
        for (let k = 0; k < 3; k++) {
          min[k] = Math.min(min[k], j[k]);
          max[k] = Math.max(max[k], j[k]);
        }
      }
  }
  if (!Number.isFinite(max[2])) throw new Error("No joint to frame (check poseProblem first)");
  return {
    min: [min[0] - FOCUS_MARGIN_M, min[1] - FOCUS_MARGIN_M, 0],
    max: [max[0] + FOCUS_MARGIN_M, max[1] + FOCUS_MARGIN_M, max[2] + FOCUS_HEADROOM_M],
  };
}

/**
 * How the pose view arranges valid sequences so that every one is in view:
 * overlaid, the others are aligned to the first (`alignTo`, as the pose
 * research proposes: hip midpoint and court end); side by side, each panel's
 * camera is moved (and turned for the other end) to its own player. The focus
 * covers every valid joint (`poseFocus`).
 */
export function poseLayout(sequences: readonly PoseSequence[], arrangement: PoseArrangement): PoseLayout {
  if (sequences.length === 0) throw new Error("poseLayout needs at least one sequence");
  const reference = sequences[0];
  const refAnchor = anchorOf(reference);
  if (!refAnchor) throw new Error("The first sequence has no anchor (check poseProblem first)");
  for (const s of sequences) if (!anchorOf(s)) throw new Error(`Sequence ${s.id} has no anchor (check poseProblem first)`);
  const focus = poseFocus(sequences);
  if (arrangement === "overlay") {
    return {
      focus,
      panels: [{ key: "overlay", sequences: sequences.map((s, i) => (i === 0 ? s : alignTo(s, reference))), view: null }],
    };
  }
  return {
    focus,
    panels: sequences.map((s, i) => {
      const anchor = anchorOf(s) as CourtVec3;
      return { key: s.id, sequences: [s], view: i === 0 ? null : { from: refAnchor, to: anchor, turn: s.side !== reference.side } };
    }),
  };
}

/** Ghost times drawn at `time`: at its own time the figure itself is there, and a ghost would only blur it. */
export function visibleGhostTimes(ghostTimes: readonly number[], time: number): number[] {
  return ghostTimes.filter((t) => Math.abs(t - time) > 1 / 60);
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
