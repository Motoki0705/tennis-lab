/**
 * Reads the API's `body_motion.v1` blocks: the bodies and the ball of a point
 * or of a set of shots, as numbers on consecutive video frames
 * (`src/tennis_scene/analytics/body_motion.py`, which also writes the golden
 * file this decoder is tested against). Frames without a value stay masked;
 * nothing is filled in.
 *
 * Positions come out in metres in the court frame of `lib/stage/coords.ts`,
 * rotations as quaternions (x, y, z, w): the pelvis from the rig's frame to the
 * court, every other joint relative to its parent.
 */
export const BODY_JOINTS = 22;
const ROOT_STEPS_PER_M = 1000;
const BALL_STEPS_PER_M = 500;
const ROTATION_STEPS_PER_RAD = 4096;
const BODY_CHANNELS = 3 + 3 * BODY_JOINTS;
const BALL_CHANNELS = 3;

export interface BodyTrack {
  /** Court position of the body's root, 3 per frame. */
  root: Float32Array;
  /** Quaternions, 4 per joint and 22 joints per frame. */
  joints: Float32Array;
  /** 1 where the body was placed. */
  valid: Uint8Array;
}

export interface MotionBlock {
  frames: number;
  bodies: BodyTrack[];
  /** Court position of the ball, 3 per frame. */
  ball: Float32Array;
  ballValid: Uint8Array;
}

/** Bytes of one uncompressed block. */
export function motionBlockBytes(bodies: number, frames: number): number {
  return frames * (bodies * (2 * BODY_CHANNELS + 1) + 2 * BALL_CHANNELS + 1);
}

/** The bytes behind an API payload (base64 of one zlib stream). */
export async function inflatePayload(payload: string): Promise<Uint8Array> {
  const packed = Uint8Array.from(atob(payload), (char) => char.charCodeAt(0));
  const stream = new Blob([packed]).stream().pipeThrough(new DecompressionStream("deflate"));
  return new Uint8Array(await new Response(stream).arrayBuffer());
}

/** Undoes the frame differences of one channel (low bytes, then high bytes, zigzag coded) into `out`. */
function readChannels(bytes: Uint8Array, offset: number, frames: number, channels: number, out: Int16Array) {
  const high = offset + frames * channels;
  for (let channel = 0; channel < channels; channel++) {
    let value = 0;
    for (let frame = 0; frame < frames; frame++) {
      const at = channel * frames + frame;
      const zigzag = bytes[offset + at] | (bytes[high + at] << 8);
      // Differences wrap at 16 bits, as they were written.
      value = ((value + ((zigzag >> 1) ^ -(zigzag & 1))) << 16) >> 16;
      out[frame * channels + channel] = value;
    }
  }
}

function readMask(bytes: Uint8Array, offset: number, frames: number): Uint8Array {
  const mask = bytes.slice(offset, offset + frames);
  if (mask.some((value) => value > 1)) throw new Error("A body motion mask must be 0 or 1.");
  return mask;
}

/** Writes the quaternion of a rotation vector. */
function writeQuaternion(x: number, y: number, z: number, out: Float32Array, at: number) {
  const angle = Math.hypot(x, y, z);
  const s = angle < 1e-8 ? 0.5 : Math.sin(angle / 2) / angle;
  out[at] = x * s;
  out[at + 1] = y * s;
  out[at + 2] = z * s;
  out[at + 3] = Math.cos(angle / 2);
}

/**
 * One block of `bodies` tracks and the ball, starting at `offset`.
 * `halfTurn` turns everything by 180° about the vertical, which brings a clip
 * recorded after an odd number of end changes into the court frame.
 */
export function decodeMotionBlock(
  bytes: Uint8Array, offset: number, bodies: number, frames: number, halfTurn: boolean,
): MotionBlock {
  if (!(bodies >= 1 && frames >= 1) || offset + motionBlockBytes(bodies, frames) > bytes.length) {
    throw new Error("A body motion block is shorter than its bodies and frames.");
  }
  const sign = halfTurn ? -1 : 1;
  const tracks: BodyTrack[] = [];
  const raw = new Int16Array(frames * BODY_CHANNELS);
  let at = offset;
  for (let body = 0; body < bodies; body++) {
    readChannels(bytes, at, frames, BODY_CHANNELS, raw);
    at += 2 * frames * BODY_CHANNELS;
    const root = new Float32Array(frames * 3);
    const joints = new Float32Array(frames * BODY_JOINTS * 4);
    for (let frame = 0; frame < frames; frame++) {
      const from = frame * BODY_CHANNELS;
      root[frame * 3] = (sign * raw[from]) / ROOT_STEPS_PER_M;
      root[frame * 3 + 1] = (sign * raw[from + 1]) / ROOT_STEPS_PER_M;
      root[frame * 3 + 2] = raw[from + 2] / ROOT_STEPS_PER_M;
      for (let joint = 0; joint < BODY_JOINTS; joint++) {
        const r = from + 3 + joint * 3;
        writeQuaternion(
          raw[r] / ROTATION_STEPS_PER_RAD, raw[r + 1] / ROTATION_STEPS_PER_RAD, raw[r + 2] / ROTATION_STEPS_PER_RAD,
          joints, (frame * BODY_JOINTS + joint) * 4,
        );
      }
      if (halfTurn) {
        // Half a turn about z before the pelvis rotation: (0, 0, 1, 0) * q.
        const q = frame * BODY_JOINTS * 4;
        const [x, y, z, w] = [joints[q], joints[q + 1], joints[q + 2], joints[q + 3]];
        joints[q] = -y;
        joints[q + 1] = x;
        joints[q + 2] = w;
        joints[q + 3] = -z;
      }
    }
    tracks.push({ root, joints, valid: readMask(bytes, at, frames) });
    at += frames;
  }
  const ballRaw = new Int16Array(frames * BALL_CHANNELS);
  readChannels(bytes, at, frames, BALL_CHANNELS, ballRaw);
  at += 2 * frames * BALL_CHANNELS;
  const ball = new Float32Array(frames * 3);
  for (let frame = 0; frame < frames; frame++) {
    ball[frame * 3] = (sign * ballRaw[frame * 3]) / BALL_STEPS_PER_M;
    ball[frame * 3 + 1] = (sign * ballRaw[frame * 3 + 1]) / BALL_STEPS_PER_M;
    ball[frame * 3 + 2] = ballRaw[frame * 3 + 2] / BALL_STEPS_PER_M;
  }
  return { frames, bodies: tracks, ball, ballValid: readMask(bytes, at, frames) };
}
