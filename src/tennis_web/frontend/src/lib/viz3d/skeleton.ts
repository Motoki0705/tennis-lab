/**
 * Body pose as a joint skeleton. The parts draw joints and bones only (no
 * mesh). Joint positions are court metres (`coords.ts`), times are seconds from
 * the contact (t = 0).
 *
 * COCO17 is the format of the shot pose research (#3612: triangulated COCO17,
 * contact at 0, quality reasons); SMPL's 22 or 24 joints are accepted as well.
 */
import { type CourtVec3, type GroundRect, isFiniteVec3 } from "./coords";
import { groundAround, withinCourtLimit } from "./court-frame";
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

/** A pose at one frame. `null` joints are missing (not observed or withheld) and are not drawn. */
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
  /** Frame rate of `frames` (per second). */
  fps: number;
  /**
   * One entry per video frame, consecutive frames 1/fps apart; seconds from
   * the contact. A frame where nothing was observed stays in the list with
   * `null` joints, so a gap is in the data, never guessed from the times.
   */
  frames: readonly PoseFrame[];
  /**
   * The span the contact may be in (the annotation's width, seconds), shown
   * on the time slider. `null` when the backend gives none.
   */
  contactWindow: { start: number; end: number } | null;
  /** Why joints or values are withheld, as the backend reports them. Shown as given. */
  qualityNotes: readonly string[];
  /**
   * The ball at each frame of `frames` (same order and length), `null` in a
   * frame without a valid ball (#3612: `ball_3d_valid`). `null` when the
   * backend gives no ball at all.
   */
  ball: readonly (CourtVec3 | null)[] | null;
  point: PointLink | null;
}

/** Most frames of one sequence (30 s at 30 fps). */
export const MAX_POSE_FRAMES = 900;
/**
 * How far off (in frames) a time may be and still be read as exact. A step
 * between neighbouring frames may be this far off 1/fps (timestamps are
 * rounded; a skipped frame is a whole frame), and a time this close to a
 * frame's time is that frame (`framePosition`): no float equality decides it.
 */
export const FRAME_TIME_TOLERANCE = 0.25;
/** Most sequences compared at once, and most fixed-time ghosts per figure. */
export const MAX_POSE_SEQUENCES = 4;
export const MAX_GHOST_TIMES = 3;

export type PoseProblem =
  | "no_frames"
  | "joint_count"
  | "non_finite"
  | "bad_fps"
  | "frame_step"
  | "too_many_frames"
  | "bad_contact_window"
  | "ball_frame_count"
  | "out_of_range"
  | "no_hips";

export const POSE_PROBLEM_LABEL: Record<PoseProblem, string> = {
  no_frames: "姿勢のフレームがない",
  joint_count: "関節の数が骨格の定義と違う",
  non_finite: "数値でない値がある",
  bad_fps: "フレームレートが正しくない",
  frame_step: "フレームが1コマずつ並んでいない（欠けたフレームも関節をnullにして並べる）",
  too_many_frames: `フレームが多すぎる（${MAX_POSE_FRAMES}を超える）`,
  bad_contact_window: "打点の時刻幅が正しくない",
  ball_frame_count: "ボールの点の数がフレームの数と違う",
  out_of_range: "範囲外（コートから遠すぎる関節・ボールがある）",
  no_hips: "両腰がそろったフレームがない（位置を決められない）",
};

export function poseProblem(sequence: PoseSequence): PoseProblem | null {
  const def = SKELETONS[sequence.skeleton];
  if (sequence.frames.length === 0) return "no_frames";
  if (sequence.frames.length > MAX_POSE_FRAMES) return "too_many_frames";
  const fps = sequence.fps;
  if (!(Number.isFinite(fps) && fps > 0)) return "bad_fps";
  for (let i = 0; i < sequence.frames.length; i++) {
    const frame = sequence.frames[i];
    if (frame.joints.length !== def.joints.length) return "joint_count";
    if (!Number.isFinite(frame.t)) return "non_finite";
    if (i > 0 && Math.abs((frame.t - sequence.frames[i - 1].t) * fps - 1) > FRAME_TIME_TOLERANCE) return "frame_step";
    for (const joint of frame.joints) if (joint !== null && !isFiniteVec3(joint)) return "non_finite";
  }
  const ball = sequence.ball;
  if (ball) {
    if (ball.length !== sequence.frames.length) return "ball_frame_count";
    for (const p of ball) if (p !== null && !isFiniteVec3(p)) return "non_finite";
  }
  for (const point of posePoints(sequence)) if (!withinCourtLimit(point)) return "out_of_range";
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

/** Where a sequence is at one time: on frame `a` (`b === a`, `w = 0`), or between frames `a` and `b = a + 1`, `w` of the way to `b`. */
export interface FramePosition {
  a: number;
  b: number;
  w: number;
}

/**
 * The frame at `t`: the frame within `FRAME_TIME_TOLERANCE` of it, else the
 * two neighbouring frames. `null` outside the frames (beyond the tolerance).
 */
export function framePosition(sequence: PoseSequence, t: number): FramePosition | null {
  const frames = sequence.frames;
  const n = frames.length;
  const tolerance = FRAME_TIME_TOLERANCE / sequence.fps;
  if (n === 0 || !(t >= frames[0].t - tolerance && t <= frames[n - 1].t + tolerance)) return null;
  // The first frame at or after `t` (n when none), by bisection.
  let lo = 0;
  let hi = n;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (frames[mid].t < t) lo = mid + 1;
    else hi = mid;
  }
  for (const k of [lo - 1, lo]) if (k >= 0 && k < n && Math.abs(t - frames[k].t) <= tolerance) return { a: k, b: k, w: 0 };
  return { a: lo - 1, b: lo, w: (t - frames[lo - 1].t) / (frames[lo].t - frames[lo - 1].t) };
}

/** Linear between two points; `null` when either is missing (nothing is made up across a missing frame). */
function between(p: CourtVec3 | null, q: CourtVec3 | null, w: number): CourtVec3 | null {
  if (p === null || q === null) return null;
  if (w === 0) return p;
  return [p[0] + (q[0] - p[0]) * w, p[1] + (q[1] - p[1]) * w, p[2] + (q[2] - p[2]) * w];
}

/**
 * The pose at time `t` (`framePosition`): a frame as it is, or linear between
 * the two neighbouring frames (one frame apart, `poseProblem`), where a joint
 * missing in either stays missing. `null` outside the sequence.
 */
export function samplePose(sequence: PoseSequence, t: number): SampledPose | null {
  const span = framePosition(sequence, t);
  if (!span) return null;
  const a = sequence.frames[span.a].joints;
  const b = sequence.frames[span.b].joints;
  const joints = a.map((ja, i) => between(ja, b[i], span.w));
  return { joints, present: joints.filter((j) => j !== null).length };
}

/**
 * The ball position at `t`, linear between the two neighbouring frames.
 * `null` outside the frames, and when either neighbouring frame has no ball.
 */
export function sampleBall(sequence: PoseSequence, t: number): CourtVec3 | null {
  const ball = sequence.ball;
  const span = framePosition(sequence, t);
  if (!ball || !span) return null;
  return between(ball[span.a], ball[span.b], span.w);
}

/**
 * The ball's path up to `t` as runs of consecutive frames with a ball: a frame
 * without one (`null`) ends a run, so nothing is drawn across it. Between two
 * frames the last run ends at the ball's position at `t` (`sampleBall`). A run
 * of one point (a ball seen in a single frame) is kept: the caller draws it as
 * a dot.
 */
export function ballTrail(sequence: PoseSequence, t: number): CourtVec3[][] {
  const ball = sequence.ball;
  if (!ball) return [];
  const frames = sequence.frames;
  if (frames.length === 0) return [];
  const span = framePosition(sequence, t);
  // The frames passed by `t`: up to its frame (or the one before it), all after the sequence, none before.
  const last = span ? span.a : t > frames[frames.length - 1].t ? frames.length - 1 : -1;
  const runs: CourtVec3[][] = [];
  let run: CourtVec3[] = [];
  for (let i = 0; i <= last; i++) {
    const p = ball[i];
    if (p) {
      run.push(p);
      continue;
    }
    if (run.length > 0) runs.push(run);
    run = [];
  }
  const now = span && span.w > 0 ? between(ball[span.a], ball[span.b], span.w) : null;
  if (now) run.push(now);
  if (run.length > 0) runs.push(run);
  return runs;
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
    ball: sequence.ball && sequence.ball.map((p) => (p ? move(p) : null)),
  };
}

export type PoseArrangement = "panels" | "overlay";

export interface PoseLayout {
  /** What the camera keeps in view: every valid joint of every frame, as each panel sees it. */
  focus: ViewFocus;
  /** The ground drawn (`groundAround`): the stage with every joint and ball point the panels draw, where they draw it. */
  ground: GroundRect;
  /** Panels in order; side-by-side panels after the first say where their camera stands. */
  panels: { key: string; sequences: PoseSequence[]; view: PanelView | null }[];
}

/** Room kept around the joints in the default view (metres): sideways, and above the highest joint. */
const FOCUS_MARGIN_M = 0.5;
const FOCUS_HEADROOM_M = 0.25;

/**
 * The heights the figures span (metres): from the ground, or from the lowest
 * joint when one is below it (a triangulated foot), up to the highest joint.
 * Shared by the 3D focus (`poseFocus`) and the 2D back view (`back-view.ts`),
 * so both keep the same joints in view. `null` without a valid joint.
 */
export function poseHeightRange(sequences: readonly PoseSequence[]): { low: number; high: number } | null {
  let low = 0;
  let high = -Infinity;
  for (const s of sequences)
    for (const f of s.frames)
      for (const j of f.joints) {
        if (!j) continue;
        low = Math.min(low, j[2]);
        high = Math.max(high, j[2]);
      }
  return Number.isFinite(high) ? { low, high: Math.max(0, high) } : null;
}

/**
 * The box holding every joint of every frame of the sequences, as the shared
 * camera sees them: each one moved onto the first one's hips and end
 * (`alignTo`; side-by-side panels move their camera the same way). From the
 * ground (or the lowest joint below it) up (`poseHeightRange`), with a margin,
 * so a raised arm or a step stays in view.
 */
export function poseFocus(sequences: readonly PoseSequence[]): ViewFocus {
  if (sequences.length === 0) throw new Error("poseFocus needs at least one sequence");
  const min: [number, number] = [Infinity, Infinity];
  const max: [number, number] = [-Infinity, -Infinity];
  for (const [i, s] of sequences.entries()) {
    const aligned = i === 0 ? s : alignTo(s, sequences[0]);
    for (const f of aligned.frames)
      for (const j of f.joints) {
        if (!j) continue;
        for (let k = 0; k < 2; k++) {
          min[k] = Math.min(min[k], j[k]);
          max[k] = Math.max(max[k], j[k]);
        }
      }
  }
  // Aligning moves the joints over the ground only, so the heights are the sequences' own.
  const heights = poseHeightRange(sequences);
  if (!heights) throw new Error("No joint to frame (check poseProblem first)");
  return {
    kind: "subject",
    min: [min[0] - FOCUS_MARGIN_M, min[1] - FOCUS_MARGIN_M, heights.low],
    max: [max[0] + FOCUS_MARGIN_M, max[1] + FOCUS_MARGIN_M, heights.high + FOCUS_HEADROOM_M],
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
  const panels: PoseLayout["panels"] =
    arrangement === "overlay"
      ? [{ key: "overlay", sequences: sequences.map((s, i) => (i === 0 ? s : alignTo(s, reference))), view: null }]
      : sequences.map((s, i) => {
          const anchor = anchorOf(s) as CourtVec3;
          return { key: s.id, sequences: [s], view: i === 0 ? null : { from: refAnchor, to: anchor, turn: s.side !== reference.side } };
        });
  return { focus, ground: groundAround(panels.flatMap((p) => p.sequences.flatMap(posePoints))), panels };
}

/** Every point a sequence draws: its joints and its ball, over all frames. */
function posePoints(sequence: PoseSequence): CourtVec3[] {
  const points: CourtVec3[] = [];
  for (const f of sequence.frames) for (const j of f.joints) if (j) points.push(j);
  for (const b of sequence.ball ?? []) if (b) points.push(b);
  return points;
}

/** A sequence's ghost times drawn at `time`: at the same frame (`FRAME_TIME_TOLERANCE`) the figure itself is there, and a ghost would only blur it. */
export function visibleGhostTimes(sequence: PoseSequence, ghostTimes: readonly number[], time: number): number[] {
  return ghostTimes.filter((t) => Math.abs(t - time) > FRAME_TIME_TOLERANCE / sequence.fps);
}

/**
 * The times the time slider steps through: every frame of every sequence, in
 * order. Frames of different sequences within `FRAME_TIME_TOLERANCE` (of the
 * finest one's frames) of a step's first frame are that step, so each
 * sequence reads the step as its own frame (`framePosition`).
 */
export function poseTimeline(sequences: readonly PoseSequence[]): number[] {
  if (sequences.length === 0) return [];
  const tolerance = FRAME_TIME_TOLERANCE / Math.max(...sequences.map((s) => s.fps));
  const times = sequences.flatMap((s) => s.frames.map((f) => f.t)).sort((a, b) => a - b);
  const steps: number[] = [];
  for (const t of times) if (steps.length === 0 || t - steps[steps.length - 1] > tolerance) steps.push(t);
  return steps;
}

/** The step of the timeline nearest to `t` (the first on a tie). */
export function nearestStep(timeline: readonly number[], t: number): number {
  if (timeline.length === 0) throw new Error("The timeline is empty");
  let best = 0;
  for (let i = 1; i < timeline.length; i++) if (Math.abs(timeline[i] - t) < Math.abs(timeline[best] - t)) best = i;
  return best;
}

/**
 * How long playback holds each step (seconds of data): until the next step,
 * and the last one a frame of the finest sequence (`1 / fps`), the same as
 * the others, before playback returns to the first.
 */
export function stepDurations(timeline: readonly number[], sequences: readonly PoseSequence[]): number[] {
  if (timeline.length === 0) return [];
  if (sequences.length === 0) throw new Error("A timeline needs its sequences");
  const frame = 1 / Math.max(...sequences.map((s) => s.fps));
  return timeline.map((t, i) => (i + 1 < timeline.length ? timeline[i + 1] - t : frame));
}

/** The playback speeds offered (× real time), slowed like video so a swing can be followed. */
export const PLAYBACK_SPEEDS = [0.25, 0.5, 1] as const;
export type PlaybackSpeed = (typeof PLAYBACK_SPEEDS)[number];

export interface PlaybackState {
  step: number;
  /** Data seconds the step has been shown. */
  heldSec: number;
}

/**
 * One draw of playback, `dataSec` of data later (elapsed time × speed): the
 * step moves on by one once it has been held its duration (`stepDurations`),
 * the last back to the first. Never more than one, so no frame is skipped;
 * a draw slower than a frame plays slower than the speed instead of piling
 * up a backlog.
 */
/** Rounding slack for timeline timestamps (rounded to 1e-6 s) so a 60 Hz draw is not pushed to an extra draw. */
const PLAYBACK_EPS_SEC = 1e-6;

export function advancePlayback(durations: readonly number[], state: PlaybackState, dataSec: number): PlaybackState {
  if (!Number.isInteger(state.step) || state.step < 0 || state.step >= durations.length) throw new Error(`Step ${state.step} is not on the timeline`);
  if (!(dataSec >= 0 && Number.isFinite(dataSec))) throw new Error(`Playback cannot move by ${dataSec} s`);
  const held = state.heldSec + dataSec;
  const duration = durations[state.step];
  if (held + PLAYBACK_EPS_SEC < duration) return { step: state.step, heldSec: held };
  const next = (state.step + 1) % durations.length;
  // Start the newly shown step from zero held time so a long pause before this draw never eats its display time.
  return { step: next, heldSec: 0 };
}

/**
 * Playback from `startStep` at `speed`, driven by draw times (milliseconds,
 * e.g. `requestAnimationFrame`'s): returns the step to show at each draw.
 * The first draw shows the start step.
 */
export function playbackClock(durations: readonly number[], startStep: number, speed: number): (nowMs: number) => number {
  if (!(speed > 0 && Number.isFinite(speed))) throw new Error(`Playback speed must be positive (got ${speed})`);
  let state: PlaybackState = { step: startStep, heldSec: 0 };
  let last: number | null = null;
  return (nowMs) => {
    if (last !== null && nowMs < last) throw new Error("Draw times must not go back");
    state = advancePlayback(durations, state, last === null ? 0 : ((nowMs - last) / 1000) * speed);
    last = nowMs;
    return state.step;
  };
}
