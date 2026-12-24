/**
 * The hitter's own frame: x to their right, y towards the net, z up, with the
 * ground under their hips as the origin at every moment. Two swings laid over
 * each other in it differ in posture, not in where on the court they were.
 */
import { BODY_JOINTS } from "./block";
import { bodySteps, type ShotClip } from "./clip";
import { type BodyRig, emptyPose, jointPositions, samplePose } from "./rig";

type Chain = Pick<BodyRig, "parents" | "pelvisOffset">;

export interface HitterFrame {
  /** 1 when the hitter faces +y on the court. */
  forward: 1 | -1;
  /** Court x and y of the hips on every frame. */
  origins: Float32Array;
}

/** The 22 joints on the court at the contact, where every clip has its body. */
function courtJoints(chain: Chain, clip: ShotClip): Float32Array {
  const pose = emptyPose();
  if (!samplePose(clip.motion, bodySteps(clip.motion), clip.contact, pose)) throw new Error(`Shot ${clip.shotId} has no body at its contact.`);
  return jointPositions(chain, clip.bones, pose.root, pose.joints);
}

/**
 * `hips` is where the hips were measured at the contact; the drawn body
 * carries the frame from there, so the ball at the contact keeps its measured
 * distance.
 */
export function hitterFrame(chain: Chain, clip: ShotClip, hips: readonly [number, number] | null): HitterFrame {
  const met = courtJoints(chain, clip);
  const pose = emptyPose();
  const steps = bodySteps(clip.motion);
  const shift = hips === null ? [0, 0] : [hips[0] - met[0], hips[1] - met[1]];
  const origins = new Float32Array(clip.frames * 2);
  let last = [met[0], met[1]];
  const place = (frame: number) => {
    // A frame without a body keeps the place of the last one; the figure is hidden there.
    if (samplePose(clip.motion, steps, frame, pose)) last = [...jointPositions(chain, clip.bones, pose.root, pose.joints).subarray(0, 2)];
    origins.set([last[0] + shift[0], last[1] + shift[1]], frame * 2);
  };
  const contact = Math.round(clip.contact);
  for (let frame = contact; frame < clip.frames; frame++) place(frame);
  last = [met[0], met[1]];
  for (let frame = contact - 1; frame >= 0; frame--) place(frame);
  return { forward: (hips?.[1] ?? met[1]) < 0 ? 1 : -1, origins };
}

/** The origin at a time given in frames, between two frames on the straight line. */
export function originAt({ origins }: HitterFrame, position: number): [x: number, y: number] {
  const last = origins.length / 2 - 1;
  const clamped = Math.min(Math.max(position, 0), last);
  const low = Math.min(Math.floor(clamped), Math.max(last - 1, 0));
  const [a, b, mix] = [low * 2, Math.min(low + 1, last) * 2, clamped - low];
  return [origins[a] + (origins[b] - origins[a]) * mix, origins[a + 1] + (origins[b + 1] - origins[a + 1]) * mix];
}

/** A court point in the hitter's frame; mirrored for someone laid over a hitter of the other hand. */
export function toHitter(forward: 1 | -1, mirrored: boolean, origin: readonly [number, number], point: ArrayLike<number>, at = 0): [number, number, number] {
  const x = (point[at] - origin[0]) * forward;
  return [mirrored ? -x : x, (point[at + 1] - origin[1]) * forward, point[at + 2]];
}

/** The 22 joints at the contact in the hitter's frame. */
export function contactJoints(chain: Chain, clip: ShotClip, frame: HitterFrame, mirrored: boolean): Float32Array {
  const joints = courtJoints(chain, clip);
  const origin = originAt(frame, clip.contact);
  for (let joint = 0; joint < BODY_JOINTS; joint++) joints.set(toHitter(frame.forward, mirrored, origin, joints, joint * 3), joint * 3);
  return joints;
}
