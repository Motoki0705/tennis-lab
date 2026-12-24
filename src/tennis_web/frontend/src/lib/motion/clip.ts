/** Motion answers of the API, decoded for the 3D views. */
import { announcedBytes, type MotionPerson, type PointMotion, type ShotMotionSet } from "@/lib/contract/motion";

import { type BodyTrack, decodeMotionBlock, inflatePayload, motionBlockBytes } from "./block";
import type { PlayerBones } from "./rig";

type Vec3 = [number, number, number];

export interface PointTrack {
  /** Null for a track whose body was never placed. */
  bones: PlayerBones | null;
  people: MotionPerson[];
  motion: BodyTrack;
}

/** Everyone and the ball on every frame of a point. */
export interface PointClip {
  pointId: string;
  fps: number;
  frames: number;
  tracks: PointTrack[];
  ball: Float32Array;
  ballValid: Uint8Array;
}

/** The hitter and the ball around one contact. */
export interface ShotClip {
  shotId: string;
  fps: number;
  frames: number;
  /** The contact on the clip's frame axis; not a whole number when it was fitted between frames. */
  contact: number;
  bones: PlayerBones;
  motion: BodyTrack;
  ball: Float32Array;
  ballValid: Uint8Array;
}

export async function pointClip({ pointId, sequence }: PointMotion): Promise<PointClip | null> {
  if (sequence === null) return null;
  const { fps, frames, halfTurn, tracks } = sequence;
  const bytes = await inflatePayload(sequence.payload);
  if (bytes.length !== motionBlockBytes(tracks.length, frames)) throw new Error(`The motion of ${pointId} has the wrong size.`);
  const block = decodeMotionBlock(bytes, 0, tracks.length, frames, halfTurn);
  return {
    pointId, fps, frames, ball: block.ball, ballValid: block.ballValid,
    tracks: tracks.map(({ body, people }, i) => ({ bones: body, people, motion: block.bodies[i] })),
  };
}

/** The swings of a set by shot. A swing whose body was not placed at the contact cannot be laid beside another one, so it has no clip. */
export async function shotClips(set: ShotMotionSet): Promise<Map<string, ShotClip>> {
  const clips = new Map<string, ShotClip>();
  if (set.shots.length === 0) return clips;
  const bytes = await inflatePayload(set.payload);
  if (bytes.length !== announcedBytes(set.shots)) throw new Error(`The ${set.stroke} motions of ${set.playerId} have the wrong size.`);
  let offset = 0;
  for (const { shotId, fps, frames, contactIndex, halfTurn, body } of set.shots) {
    const block = decodeMotionBlock(bytes, offset, 1, frames, halfTurn);
    offset += motionBlockBytes(1, frames);
    if (!block.bodies[0].valid[Math.round(contactIndex)]) continue;
    clips.set(shotId, { shotId, fps, frames, contact: contactIndex, bones: body, motion: block.bodies[0], ball: block.ball, ballValid: block.ballValid });
  }
  return clips;
}

export function personAt(people: readonly MotionPerson[], frame: number): MotionPerson | null {
  return people.find(({ startFrame, endFrame }) => frame >= startFrame && frame < endFrame) ?? null;
}

/**
 * The frames from which a body moved on to the next frame: it was placed on
 * both, as the same person. Only on these steps is a pose drawn between two
 * frames.
 */
export function bodySteps({ valid }: Pick<BodyTrack, "valid">, people: readonly MotionPerson[] | null = null): Uint8Array {
  const who = (frame: number) => (people === null ? null : personAt(people, frame)?.playerId ?? null);
  return Uint8Array.from(valid, (placed, frame) => Number(placed === 1 && valid[frame + 1] === 1 && who(frame) === who(frame + 1)));
}

/** A ball faster than this between two frames is a jump of the reconstruction, not a stroke. */
const MAX_BALL_MPS = 60;

/**
 * The ball's frames from which the ball flew to the next frame without a gap
 * or a jump. Only these steps are drawn as a trail.
 */
export function ballSteps(clip: Pick<PointClip, "ball" | "ballValid" | "fps">): Uint8Array {
  const { ball, ballValid, fps } = clip;
  const steps = new Uint8Array(ballValid.length);
  for (let frame = 0; frame + 1 < ballValid.length; frame++) {
    if (!ballValid[frame] || !ballValid[frame + 1]) continue;
    const at = frame * 3;
    const length = Math.hypot(ball[at + 3] - ball[at], ball[at + 4] - ball[at + 1], ball[at + 5] - ball[at + 2]);
    steps[frame] = Number(length * fps <= MAX_BALL_MPS);
  }
  return steps;
}

/** The ball at a time given in frames, into `out`; false where it was not seen. Between frames it follows the drawn step only. */
export function sampleBall(clip: Pick<PointClip, "ball" | "ballValid">, steps: Uint8Array, position: number, out: Float32Array): boolean {
  const last = clip.ballValid.length - 1;
  const clamped = Math.min(Math.max(position, 0), last);
  const low = Math.floor(clamped);
  const mix = clamped - low;
  if (mix > 1e-4 && steps[low]) {
    for (let k = 0; k < 3; k++) out[k] = clip.ball[low * 3 + k] * (1 - mix) + clip.ball[low * 3 + 3 + k] * mix;
    return true;
  }
  const nearest = Math.round(clamped);
  if (!clip.ballValid[nearest]) return false;
  for (let k = 0; k < 3; k++) out[k] = clip.ball[nearest * 3 + k];
  return true;
}

/**
 * The ball's way over the last `seconds` up to a time given in frames, oldest
 * first and ending at the ball: the frames it passed (`frame` may lie between
 * two of the video) and its places there. It starts anew after a gap or a
 * jump, and is empty where the ball was not seen.
 */
export function ballTrail(clip: Pick<PointClip, "ball" | "ballValid" | "fps">, steps: Uint8Array, position: number, seconds: number): { frame: number; at: Vec3 }[] {
  const spot = new Float32Array(3);
  if (!sampleBall(clip, steps, position, spot)) return [];
  const now = Math.min(Math.max(position, 0), clip.ballValid.length - 1);
  const trail: { frame: number; at: Vec3 }[] = [{ frame: now, at: [spot[0], spot[1], spot[2]] }];
  // On a drawn step the ball has just left a frame; otherwise it stands at its nearest one, which may be the next.
  let frame = (steps[Math.floor(now)] ? Math.ceil(now) : Math.round(now)) - 1;
  for (; frame > now - seconds * clip.fps && steps[frame]; frame--) {
    trail.unshift({ frame, at: [clip.ball[frame * 3], clip.ball[frame * 3 + 1], clip.ball[frame * 3 + 2]] });
  }
  return trail;
}
