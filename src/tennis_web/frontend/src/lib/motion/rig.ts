/**
 * The figure the 3D views pose: one mean-shape body mesh with the 22-joint rig
 * of `body_motion.v1` (`public/body/`, written by
 * `scripts/export_body_rig.py`; licence in its ATTRIBUTION.txt). The player's
 * own bone lengths and scale come with the motion.
 */
import { BODY_JOINTS, type BodyTrack } from "./block";

/** Joint indices of the rig that the views name. */
export const JOINT = {
  pelvis: 0, leftHip: 1, rightHip: 2, leftKnee: 4, rightKnee: 5, leftAnkle: 7, rightAnkle: 8, leftFoot: 10, rightFoot: 11,
  neck: 12, head: 15, leftShoulder: 16, rightShoulder: 17, leftElbow: 18, rightElbow: 19, leftWrist: 20, rightWrist: 21,
} as const;

type Vec3 = [number, number, number];

/** Where the figure's clothes end on the rest pose (`OutfitCuts` in the exporter): |x| for the sleeve, y for the rest. */
export interface OutfitCuts {
  sleeve: number;
  collar: number;
  hem: number;
  shorts: number;
  socks: number;
  shoes: number;
  /** The upper edge of the sole at z = 0, and its rise per metre forwards. */
  sole: number;
  pitch: number;
  hair: number;
}

export interface RigDescriptor {
  format: "tennis-web.body-rig.v1";
  positionStepsPerM: number;
  joints: Vec3[];
  parents: number[];
  pelvisOffset: Vec3;
  outfit: OutfitCuts;
  layout: { name: "position" | "index" | "skinIndex" | "skinWeight"; dtype: string; shape: [number, number]; byteOffset: number }[];
  payload: { file: string; bytes: number; sha256: string };
}

export interface BodyRig {
  joints: Vec3[];
  parents: number[];
  /** From the stored root to the pelvis joint, in the rig's frame. */
  pelvisOffset: Vec3;
  outfit: OutfitCuts;
  /** Metres in the rig's frame: +y up, +z the way the body faces, +x its left. */
  positions: Float32Array;
  indices: Uint16Array;
  /** The four strongest joints of each vertex and their weights in 1/255. */
  skinIndices: Uint8Array;
  skinWeights: Uint8Array;
}

const DTYPES = { position: "int16", index: "uint16", skinIndex: "uint8", skinWeight: "uint8" } as const;

/** The rig from its descriptor and payload; a payload that does not match the descriptor is refused. */
export function parseRig(descriptor: RigDescriptor, payload: ArrayBuffer): BodyRig {
  if (descriptor.format !== "tennis-web.body-rig.v1") throw new Error(`Unknown body rig format ${descriptor.format}.`);
  if (payload.byteLength !== descriptor.payload.bytes) throw new Error("The body rig payload has the wrong size.");
  if (descriptor.joints.length !== BODY_JOINTS || descriptor.parents.length !== BODY_JOINTS) {
    throw new Error(`The body rig must have ${BODY_JOINTS} joints.`);
  }
  const part = (name: keyof typeof DTYPES) => {
    const entry = descriptor.layout.find((item) => item.name === name);
    if (!entry || entry.dtype !== DTYPES[name]) throw new Error(`The body rig has no ${DTYPES[name]} ${name}.`);
    return { offset: entry.byteOffset, count: entry.shape[0] * entry.shape[1] };
  };
  const position = part("position");
  const index = part("index");
  const skinIndex = part("skinIndex");
  const skinWeight = part("skinWeight");
  return {
    joints: descriptor.joints,
    parents: descriptor.parents,
    pelvisOffset: descriptor.pelvisOffset,
    outfit: descriptor.outfit,
    positions: Float32Array.from(new Int16Array(payload, position.offset, position.count), (value) => value / descriptor.positionStepsPerM),
    indices: new Uint16Array(payload, index.offset, index.count),
    skinIndices: new Uint8Array(payload, skinIndex.offset, skinIndex.count),
    skinWeights: new Uint8Array(payload, skinWeight.offset, skinWeight.count),
  };
}

/** The bones of one player as the API sends them: offsets from each parent joint in metres, scale included. */
export interface PlayerBones {
  scale: number;
  jointOffsets: readonly (readonly number[])[];
}

/** Rotates `v` by the quaternion at `at` and adds it to `base`, into `out`. */
function rotateAdd(q: ArrayLike<number>, at: number, v: readonly number[], base: ArrayLike<number>, baseAt: number, out: Float32Array, outAt: number) {
  const [x, y, z, w] = [q[at], q[at + 1], q[at + 2], q[at + 3]];
  const tx = 2 * (y * v[2] - z * v[1]);
  const ty = 2 * (z * v[0] - x * v[2]);
  const tz = 2 * (x * v[1] - y * v[0]);
  out[outAt] = base[baseAt] + v[0] + w * tx + (y * tz - z * ty);
  out[outAt + 1] = base[baseAt + 1] + v[1] + w * ty + (z * tx - x * tz);
  out[outAt + 2] = base[baseAt + 2] + v[2] + w * tz + (x * ty - y * tx);
}

/**
 * Court positions of the 22 joints of a pose (`joints`: its quaternions,
 * `root`: its root), 3 per joint: the same chain the skinned figure follows.
 */
export function jointPositions(
  rig: Pick<BodyRig, "parents" | "pelvisOffset">, bones: PlayerBones, root: ArrayLike<number>, joints: ArrayLike<number>,
): Float32Array {
  const out = new Float32Array(BODY_JOINTS * 3);
  const world = new Float32Array(BODY_JOINTS * 4);
  for (let k = 0; k < 4; k++) world[k] = joints[k];
  rotateAdd(world, 0, rig.pelvisOffset.map((value) => value * bones.scale), root, 0, out, 0);
  for (let joint = 1; joint < BODY_JOINTS; joint++) {
    const parent = rig.parents[joint];
    rotateAdd(world, parent * 4, bones.jointOffsets[joint], out, parent * 3, out, joint * 3);
    const [ax, ay, az, aw] = world.subarray(parent * 4, parent * 4 + 4);
    const [bx, by, bz, bw] = [joints[joint * 4], joints[joint * 4 + 1], joints[joint * 4 + 2], joints[joint * 4 + 3]];
    world[joint * 4] = aw * bx + ax * bw + ay * bz - az * by;
    world[joint * 4 + 1] = aw * by - ax * bz + ay * bw + az * bx;
    world[joint * 4 + 2] = aw * bz + ax * by - ay * bx + az * bw;
    world[joint * 4 + 3] = aw * bw - ax * bx - ay * by - az * bz;
  }
  return out;
}

export interface SampledPose {
  root: Float32Array;
  joints: Float32Array;
}

export function emptyPose(): SampledPose {
  return { root: new Float32Array(3), joints: new Float32Array(BODY_JOINTS * 4) };
}

/**
 * The pose at a time given in frames, into `out`; false when the body was not
 * placed there. Between two placed frames it is interpolated (joint by joint
 * along the shorter arc), for playback slower than the video; it never bridges
 * a frame without a body.
 */
export function samplePose(track: BodyTrack, position: number, out: SampledPose): boolean {
  const last = track.valid.length - 1;
  const clamped = Math.min(Math.max(position, 0), last);
  const nearest = Math.round(clamped);
  const low = Math.floor(clamped);
  const mix = clamped - low;
  if (mix < 1e-4 || low === last || !track.valid[low] || !track.valid[low + 1]) {
    if (!track.valid[nearest]) return false;
    out.root.set(track.root.subarray(nearest * 3, nearest * 3 + 3));
    out.joints.set(track.joints.subarray(nearest * BODY_JOINTS * 4, (nearest + 1) * BODY_JOINTS * 4));
    return true;
  }
  for (let k = 0; k < 3; k++) out.root[k] = track.root[low * 3 + k] * (1 - mix) + track.root[low * 3 + 3 + k] * mix;
  const [a, b] = [low * BODY_JOINTS * 4, (low + 1) * BODY_JOINTS * 4];
  for (let q = 0; q < BODY_JOINTS * 4; q += 4) {
    let dot = 0;
    for (let k = 0; k < 4; k++) dot += track.joints[a + q + k] * track.joints[b + q + k];
    // Neighbouring video frames are a few degrees apart, so the normalized mean equals the arc to well under 0.01°.
    const toward = dot < 0 ? -mix : mix;
    let norm = 0;
    for (let k = 0; k < 4; k++) {
      const value = track.joints[a + q + k] * (1 - mix) + track.joints[b + q + k] * toward;
      out.joints[q + k] = value;
      norm += value * value;
    }
    norm = Math.sqrt(norm);
    for (let k = 0; k < 4; k++) out.joints[q + k] /= norm;
  }
  return true;
}
