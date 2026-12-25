/**
 * The bodies and the ball of a point (`/points/{id}/motion`) and of a player's
 * shots of one stroke (`/shot-motions`), body_motion.v1. The payloads are read
 * in the browser (`lib/motion/clip.ts`); here the answers are checked before
 * they are used.
 */
import { motionBlockBytes } from "@/lib/motion/block";

import type { components } from "./openapi.generated";

type Schemas = components["schemas"];
export type PointMotion = Schemas["PointMotion"];
export type PointMotionSequence = Schemas["PointMotionSequence"];
export type MotionPerson = Schemas["MotionPerson"];
export type ShotMotionSet = Schemas["ShotMotionSet"];
export type ShotMotion = Schemas["ShotMotion"];

export const BODY_MOTION_VERSION = "body_motion.v1";

const STROKES: readonly ShotMotionSet["stroke"][] = [
  "forehand", "backhand", "volley_forehand", "volley_backhand", "smash", "volley_center", "serve_overhead", "serve_underhand",
];

export function isStroke(value: string | null): value is ShotMotionSet["stroke"] {
  return (STROKES as readonly (string | null)[]).includes(value);
}

/** A motion answer built on another statistics generation than the page's. */
export class MotionGenerationMismatch extends Error {
  name = "MotionGenerationMismatch";
}

function checkHeader(answer: { generation: string; motionVersion: string }, generation: string) {
  if (answer.generation !== generation) throw new MotionGenerationMismatch(`The motion belongs to generation ${answer.generation}.`);
  if (answer.motionVersion !== BODY_MOTION_VERSION) throw new Error(`Unknown motion version ${answer.motionVersion}.`);
}

/** The point's motion for the page's generation: a sequence, or the reason there is none. */
export function checkPointMotion(motion: PointMotion, pointId: string, generation: string) {
  checkHeader(motion, generation);
  if (motion.pointId !== pointId) throw new Error(`Asked for the motion of ${pointId}, received ${motion.pointId}.`);
  const { sequence, missingReason } = motion;
  if ((sequence === null) !== (missingReason !== null)) throw new Error(`The motion of ${pointId} needs a sequence or a reason, not both.`);
  if (sequence === null) return;
  for (const { slot, people } of sequence.tracks) {
    let at = 0;
    for (const person of people) {
      if (person.startFrame < at || person.endFrame <= person.startFrame || person.endFrame > sequence.frames) {
        throw new Error(`Track ${slot} of ${pointId} lists people out of order.`);
      }
      at = person.endFrame;
    }
  }
}

/** The shots of one player and stroke, with the block each one starts at. */
export function checkShotMotions(set: ShotMotionSet, playerId: string, stroke: ShotMotionSet["stroke"], generation: string) {
  checkHeader(set, generation);
  if (set.playerId !== playerId || set.stroke !== stroke) throw new Error(`Asked for ${playerId}'s ${stroke}, received ${set.playerId}'s ${set.stroke}.`);
  if (set.unavailableReason !== null && set.shots.length > 0) throw new Error("A match without shot motions lists shots.");
  for (const shot of set.shots) {
    if (!(shot.contactIndex >= 0 && shot.contactIndex <= shot.frames - 1)) throw new Error(`The contact of ${shot.shotId} is outside its window.`);
  }
}

/** Uncompressed size of the blocks an answer announces. */
export function announcedBytes(shots: readonly Pick<ShotMotion, "frames">[]): number {
  return shots.reduce((sum, { frames }) => sum + motionBlockBytes(1, frames), 0);
}
