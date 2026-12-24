/**
 * Synthetic body motion for the demo matches, in the API's `body_motion.v1`
 * format. The four players run between the demo's own positions and swing at
 * its contacts, and the ball follows its paths; nothing here was measured.
 */
import { deflateSync } from "node:zlib";

import { Matrix4, Quaternion, Vector3 } from "three";

import { BODY_MOTION_VERSION, type PointMotion, type ShotMotionSet } from "@/lib/contract/motion";
import type { EstimationMode, MatchDetail, PlayerPosition, Point, Shot, TrajectoryPoint } from "@/lib/contract/types";
import { BODY_JOINTS, motionBlockBytes } from "@/lib/motion/block";
import { JOINT, jointPositions, type PlayerBones } from "@/lib/motion/rig";

import rig from "../../../public/body/body.json";
import { demoMatches, demoPositionPage, demoServeAnalysis, demoShotPage } from "./generate";
import { createRng } from "./random";
import { demoContactSide, demoShotPosePage } from "./shot-poses";

const FPS = 30;
/** How long a clip goes on after the last contact. */
const TAIL_SEC = 1.6;
const WINDOW_SEC = [-1.2, 0.6] as const;
const GRAVITY = 9.81;

type Stroke = NonNullable<Shot["stroke"]>;

const X = new Vector3(1, 0, 0);
const Y = new Vector3(0, 1, 0);
const about = (axis: Vector3, angle: number) => new Quaternion().setFromAxisAngle(axis, angle);
const mix = (a: number, b: number, t: number) => a + (b - a) * t;
const ease = (t: number) => t * t * (3 - 2 * t);
const clamp = (value: number, low: number, high: number) => Math.min(high, Math.max(low, value));

function hashText(text: string): number {
  let hash = 2166136261;
  for (let i = 0; i < text.length; i++) hash = Math.imul(hash ^ text.charCodeAt(i), 16777619);
  return hash >>> 0;
}

/** Int16 columns of one track: 3 root and 66 rotation values per frame, and where it is valid. */
interface RawTrack {
  values: Int16Array;
  valid: Uint8Array;
}

/** Writes one block as `src/tennis_scene/analytics/body_motion.py` does. */
export function encodeMotionBlock(bodies: readonly RawTrack[], ball: RawTrack, frames: number): Uint8Array {
  const out = new Uint8Array(motionBlockBytes(bodies.length, frames));
  let at = 0;
  for (const { values, valid } of [...bodies, ball]) {
    const channels = values.length / frames;
    for (let channel = 0; channel < channels; channel++) {
      let before = 0;
      for (let frame = 0; frame < frames; frame++) {
        const value = values[frame * channels + channel];
        const step = ((value - before) << 16) >> 16;
        const zigzag = ((step << 1) ^ (step >> 15)) & 0xffff;
        out[at + channel * frames + frame] = zigzag & 0xff;
        out[at + (channels + channel) * frames + frame] = zigzag >> 8;
        before = value;
      }
    }
    at += 2 * channels * frames;
    out.set(valid, at);
    at += frames;
  }
  return out;
}

type Vec3 = [number, number, number];
interface DemoBones extends PlayerBones {
  jointOffsets: Vec3[];
}

const OFFSETS = rig.joints.map(([x, y, z], joint) => {
  const parent = rig.parents[joint];
  return parent < 0 ? new Vector3(0, 0, 0) : new Vector3(x, y, z).sub(new Vector3(...(rig.joints[parent] as Vec3)));
});

/** The chain of joints the drawn figure follows. */
const CHAIN = { parents: rig.parents, pelvisOffset: rig.pelvisOffset as Vec3 };

function demoBones(playerId: string): DemoBones {
  const scale = createRng(hashText(`${playerId}:height`)).range(0.95, 1.05);
  return { scale, jointOffsets: OFFSETS.map((offset) => offset.clone().multiplyScalar(scale).toArray()) };
}

/** The pose of one frame: joint rotations relative to the parent. */
type Pose = Quaternion[];

/** Bends an arm so that its hand reaches `hand` (torso frame, metres from the shoulder), the elbow hanging down. */
function reach(pose: Pose, shoulder: number, hand: Vector3) {
  const [elbow, wrist] = [shoulder + 2, shoulder + 4];
  const upper = OFFSETS[elbow].length();
  const lower = OFFSETS[wrist].length();
  const distance = clamp(hand.length(), 0.18, upper + lower - 0.01);
  const toward = hand.clone().normalize();
  const along = (upper * upper - lower * lower + distance * distance) / (2 * distance);
  const pole = new Vector3(0, -1, -0.35);
  pole.addScaledVector(toward, -pole.dot(toward)).normalize();
  const bend = toward.clone().multiplyScalar(along).addScaledVector(pole, Math.sqrt(Math.max(0, upper * upper - along * along)));
  const turn = new Quaternion().setFromUnitVectors(OFFSETS[elbow].clone().normalize(), bend.clone().normalize());
  const rest = toward.multiplyScalar(distance).sub(bend).normalize().applyQuaternion(turn.clone().invert());
  pose[shoulder] = turn;
  pose[elbow] = new Quaternion().setFromUnitVectors(OFFSETS[wrist].clone().normalize(), rest);
}

/** Hand targets of a swing from its preparation to its end, in the torso frame of a right-hander, metres from the hitting shoulder. */
const SWINGS: Record<"drive" | "volley" | "overhead" | "underhand", { back: Vec3; end: Vec3; turn: [number, number] }> = {
  drive: { back: [-0.38, -0.12, -0.3], end: [0.42, 0.12, 0.28], turn: [-1.05, 0.6] },
  volley: { back: [-0.25, 0.05, 0.12], end: [0.05, -0.1, 0.45], turn: [-0.45, 0.1] },
  overhead: { back: [-0.22, 0.12, -0.28], end: [0.3, -0.3, 0.3], turn: [-0.95, 0.65] },
  underhand: { back: [-0.2, -0.3, -0.4], end: [0.25, 0.1, 0.4], turn: [-0.6, 0.4] },
};

function swingOf(stroke: Stroke): keyof typeof SWINGS {
  if (stroke === "serve_overhead" || stroke === "smash") return "overhead";
  if (stroke === "serve_underhand") return "underhand";
  return stroke.startsWith("volley") ? "volley" : "drive";
}

interface Contact {
  time: number;
  stroke: Stroke;
  /** 1: met on the player's right side, -1 on the left. */
  lateral: 1 | -1;
  ball: Vector3;
  trunk: number;
  knee: number;
}

interface Waypoint {
  time: number;
  x: number;
  y: number;
}

interface Mover {
  /** 1 when the player faces +y. */
  forward: 1 | -1;
  bones: DemoBones;
  waypoints: Waypoint[];
  contacts: Contact[];
}

function placeAt(waypoints: readonly Waypoint[], time: number): { x: number; y: number } {
  const next = waypoints.findIndex((point) => point.time >= time);
  if (next === 0) return waypoints[0];
  if (next < 0) return waypoints[waypoints.length - 1];
  const [a, b] = [waypoints[next - 1], waypoints[next]];
  const t = ease((time - a.time) / Math.max(b.time - a.time, 1e-6));
  return { x: mix(a.x, b.x, t), y: mix(a.y, b.y, t) };
}

/** One player's whole track: runs between the waypoints, a ready stance in between and a swing at each contact. */
function moverTrack(mover: Mover, frames: number): { root: Float64Array; poses: Pose[] } {
  const root = new Float64Array(frames * 3);
  const poses: Pose[] = [];
  const toCourt = (yaw: number) => {
    const facing = new Vector3(-Math.sin(yaw) * mover.forward, Math.cos(yaw) * mover.forward, 0);
    const up = new Vector3(0, 0, 1);
    return new Quaternion().setFromRotationMatrix(new Matrix4().makeBasis(up.clone().cross(facing), up, facing));
  };
  const step = 1 / FPS;
  let stride = 0;
  let yaw = 0;
  for (let frame = 0; frame < frames; frame++) {
    const time = frame * step;
    const here = placeAt(mover.waypoints, time);
    const ahead = placeAt(mover.waypoints, time + step);
    const behind = placeAt(mover.waypoints, time - step);
    const velocity = { x: (ahead.x - behind.x) / (2 * step), y: (ahead.y - behind.y) / (2 * step) };
    const speed = Math.hypot(velocity.x, velocity.y);
    stride += speed * step * (2 * Math.PI / 1.7);

    const contact = mover.contacts.find((candidate) => time > candidate.time - 0.75 && time < candidate.time + 0.5) ?? null;
    const swing = contact === null ? null : SWINGS[swingOf(contact.stroke)];
    // -1 at the end of the preparation, 0 at the contact, 1 at the end of the swing.
    const phase = contact === null ? 0 : time < contact.time ? -Math.min(1, (contact.time - time) / 0.3) : Math.min(1, (time - contact.time) / 0.3);
    const hold = contact === null ? 0 : ease(clamp(Math.min((time - contact.time + 0.75) / 0.35, (contact.time + 0.5 - time) / 0.2), 0, 1));

    // Turn towards the run while running, and sideways for the swing.
    const run = speed > 0.8 ? clamp(Math.atan2(-velocity.x * mover.forward, Math.abs(velocity.y) + 0.8), -1, 1) * clamp((speed - 0.8) / 2, 0, 1) : 0;
    const turn = swing === null ? 0 : (phase < 0 ? mix(0.1, swing.turn[0], ease(-phase)) : mix(0.1, swing.turn[1], ease(phase))) * contact!.lateral * hold;
    const wanted = mix(run, 0, hold) + turn * 0.5;
    yaw += (wanted - yaw) * 0.35;

    const trunk = mix(0.2, contact?.trunk ?? 0.2, hold) + 0.05 * clamp(speed / 4, 0, 1);
    const kneeBase = mix(0.55, contact?.knee ?? 0.55, hold);
    const pose: Pose = Array.from({ length: BODY_JOINTS }, () => new Quaternion());
    const swingLeg = clamp(speed / 4, 0, 1) * 0.75;
    for (const [side, hip, knee, ankle] of [[0, JOINT.leftHip, JOINT.leftKnee, JOINT.leftAnkle], [Math.PI, JOINT.rightHip, JOINT.rightKnee, JOINT.rightAnkle]] as const) {
      const cycle = Math.sin(stride + side);
      const lift = Math.max(0, Math.cos(stride + side)) * swingLeg;
      const bend = kneeBase + lift * 1.3;
      const flex = kneeBase / 2 + cycle * swingLeg + lift * 0.35 + trunk * 0.5;
      pose[hip] = about(new Vector3(0, 0, 1), side === 0 ? 0.13 : -0.13).multiply(about(X, -flex));
      pose[knee] = about(X, bend);
      pose[ankle] = about(X, clamp(flex - bend, -0.6, 0.6));
    }
    const lean = about(X, trunk / 3);
    const twist = about(Y, turn * 0.5 / 3);
    for (const joint of [3, 6, 9]) pose[joint] = twist.clone().multiply(lean);
    pose[JOINT.neck] = about(X, -trunk * 0.4).multiply(about(Y, -turn * 0.35));
    pose[JOINT.head] = about(X, -trunk * 0.3).multiply(about(Y, -turn * 0.35));

    // Both hands wait in front of the chest; the hitting one swings through the ball.
    const ready = (side: 1 | -1) => new Vector3(-side * 0.02, -0.3, 0.32).add(new Vector3(-side * 0.12, 0.05 * Math.sin(stride * 2), 0.02));
    const hittingRight = contact === null ? true : (contact.lateral === 1) === !contact.stroke.endsWith("backhand");
    const racketSide: 1 | -1 = hittingRight ? -1 : 1;
    const racketShoulder = hittingRight ? JOINT.rightShoulder : JOINT.leftShoulder;
    const freeShoulder = hittingRight ? JOINT.leftShoulder : JOINT.rightShoulder;
    const pelvis = toCourt(yaw).multiply(about(X, trunk * 0.25));
    pose[JOINT.pelvis] = pelvis;
    reach(pose, freeShoulder, ready(racketSide === 1 ? -1 : 1));

    // Put the lower foot on the ground, then aim the racket hand at the ball.
    const flat = (quaternions: Pose) => quaternions.flatMap((q) => q.toArray());
    const at = [here.x, here.y, 0];
    const joints = jointPositions(CHAIN, mover.bones, at, flat(pose));
    const low = Math.min(joints[JOINT.leftFoot * 3 + 2], joints[JOINT.rightFoot * 3 + 2]);
    at[2] = 0.03 - low;
    if (contact !== null && swing !== null) {
      const chest = [0, 3, 6, 9].reduce((q, joint) => q.multiply(pose[joint]), new Quaternion());
      const shoulderAt = new Vector3(joints[racketShoulder * 3], joints[racketShoulder * 3 + 1], joints[racketShoulder * 3 + 2] + at[2]);
      const toBall = contact.ball.clone().sub(shoulderAt);
      const grip = toBall.clone().multiplyScalar(Math.max(0.3, toBall.length() - 0.58) / toBall.length()).applyQuaternion(chest.clone().invert());
      const mirror = contact.lateral;
      const pick = ([x, y, z]: Vec3) => new Vector3(x * mirror, y, z);
      const hand = phase < 0 ? grip.lerp(pick(swing.back), ease(-phase)) : grip.lerp(pick(swing.end), ease(phase));
      reach(pose, racketShoulder, ready(racketSide).lerp(hand, hold));
    } else reach(pose, racketShoulder, ready(racketSide));
    root.set(at, frame * 3);
    poses.push(pose);
  }
  return { root, poses };
}

function rawTrack({ root, poses }: { root: Float64Array; poses: Pose[] }, halfTurn: boolean, valid: Uint8Array): RawTrack {
  const channels = 3 + 3 * BODY_JOINTS;
  const values = new Int16Array(poses.length * channels);
  const sign = halfTurn ? -1 : 1;
  const turned = about(new Vector3(0, 0, 1), Math.PI);
  poses.forEach((pose, frame) => {
    const at = frame * channels;
    for (let k = 0; k < 3; k++) values[at + k] = Math.round(root[frame * 3 + k] * (k < 2 ? sign : 1) * 1000);
    pose.forEach((rotation, joint) => {
      const q = joint === 0 && halfTurn ? turned.clone().multiply(rotation) : rotation.clone();
      if (q.w < 0) q.set(-q.x, -q.y, -q.z, -q.w);
      const length = Math.hypot(q.x, q.y, q.z);
      const scale = length < 1e-9 ? 0 : (2 * Math.atan2(length, q.w)) / length;
      values.set([q.x, q.y, q.z].map((v) => Math.round(v * scale * 4096)), at + 3 + joint * 3);
    });
  });
  return { values, valid };
}

/** The ball between two contacts: its demo path, then the bounce up to the next hitter. */
function ballLeg(path: readonly TrajectoryPoint[] | null, from: Vector3, landing: { x: number; y: number } | null, gap: number, to: Vector3 | null) {
  const flight = path === null ? null : path[path.length - 1][0];
  const span = to === null ? (flight ?? 0.8) : Math.min(flight ?? gap * 0.7, gap * 0.75);
  const end = path !== null ? new Vector3(...(path[path.length - 1].slice(1) as Vec3))
    : landing !== null ? new Vector3(landing.x, landing.y, 0) : new Vector3(from.x * 0.4, -Math.sign(from.y) * 8, 0);
  return (t: number): Vector3 | null => {
    if (t <= span) {
      if (path !== null && flight !== null) {
        const wanted = (t / span) * flight;
        const i = Math.max(1, path.findIndex((point) => point[0] >= wanted));
        const [a, b] = [path[i - 1], path[i]];
        const k = clamp((wanted - a[0]) / Math.max(b[0] - a[0], 1e-6), 0, 1);
        return new Vector3(mix(a[1], b[1], k), mix(a[2], b[2], k), mix(a[3], b[3], k));
      }
      const rise = (end.z - from.z + 0.5 * GRAVITY * span * span) / span;
      return new Vector3(mix(from.x, end.x, t / span), mix(from.y, end.y, t / span), Math.max(0, from.z + rise * t - 0.5 * GRAVITY * t * t));
    }
    if (to !== null) {
      const [left, whole] = [t - span, gap - span];
      const rise = (to.z - end.z + 0.5 * GRAVITY * whole * whole) / whole;
      return new Vector3(mix(end.x, to.x, left / whole), mix(end.y, to.y, left / whole), Math.max(0.03, end.z + rise * left - 0.5 * GRAVITY * left * left));
    }
    return null;
  };
}

interface DemoClip {
  frames: number;
  halfTurn: boolean;
  /** In roster order; a track is made when it is first asked for. */
  bodies: { playerId: string; bones: DemoBones; track: () => RawTrack }[];
  ball: RawTrack;
}

interface DemoMatch {
  match: MatchDetail;
  positions: PlayerPosition[];
  paths: Map<string, TrajectoryPoint[]>;
  contacts: Map<string, Contact>;
  hips: Map<string, { x: number; y: number }>;
  clips: Map<string, DemoClip | null>;
}

const matches = new Map<string, DemoMatch | null>();

function demoMatch(matchId: string, mode: EstimationMode): DemoMatch | null {
  const key = `${matchId}:${mode}`;
  const known = matches.get(key);
  if (known !== undefined) return known;
  const match = demoMatches(mode).find(({ id }) => id === matchId) ?? null;
  let result: DemoMatch | null = null;
  if (match !== null) {
    const poses = demoShotPosePage(matchId, 0, Number.MAX_SAFE_INTEGER, mode)!.rows;
    const paths = new Map<string, TrajectoryPoint[]>();
    for (const { id, trajectory } of demoShotPage(matchId, mode)!.shots) if (trajectory?.segments.length === 1) paths.set(id, trajectory.segments[0]);
    for (const { shotId, trajectory } of demoServeAnalysis(matchId, mode)!.serves) if (shotId !== null && trajectory?.segments.length === 1) paths.set(shotId, trajectory.segments[0]);
    const contacts = new Map<string, Contact>();
    const hips = new Map<string, { x: number; y: number }>();
    for (const pose of poses) {
      const form = pose.contactForm;
      if (form === null || pose.playerId === null || pose.stroke === null) continue;
      hips.set(pose.shotId, { x: form.hip[0], y: form.hip[1] });
      contacts.set(pose.shotId, {
        time: pose.timeSec + form.offsetSec, stroke: pose.stroke, lateral: demoContactSide(pose.playerId, pose.stroke), ball: new Vector3(...(form.ball as Vec3)),
        trunk: ((pose.trunkLean.valueDeg ?? 18) * Math.PI) / 180, knee: ((pose.kneeFlexion.valueDeg ?? 40) * Math.PI) / 180,
      });
    }
    result = { match, positions: demoPositionPage(matchId, 0, Number.MAX_SAFE_INTEGER, mode)!.positions, paths, contacts, hips, clips: new Map() };
  }
  matches.set(key, result);
  return result;
}

function buildClip({ match, positions, paths, contacts, hips }: DemoMatch, point: Point): DemoClip | null {
  if (point.shots.length === 0) return null;
  const last = point.shots[point.shots.length - 1].timeSec;
  const frames = Math.ceil((last + TAIL_SEC) * FPS);
  const halfTurn = (point.gameIndex ?? 0) % 2 === 1;
  const moments = [...point.shots.map(({ id, timeSec }) => ({ id: id as string | null, time: timeSec })), { id: null, time: last + 1.2 }];
  const bodies = match.sides.flatMap(({ id: side, players }) => players.map(({ id: playerId }) => {
    const bones = demoBones(playerId);
    let made: RawTrack | null = null;
    const track = () => (made ??= makeTrack());
    const makeTrack = () => {
      const waypoints = moments.flatMap(({ id, time }): Waypoint[] => {
        const row = positions.find((item) => item.pointId === point.id && item.shotId === id && item.playerId === playerId);
        const hitting = id !== null && point.shots.find((shot) => shot.id === id)?.hitter.playerId === playerId;
        const place = (hitting ? hips.get(id) : undefined) ?? row?.position ?? null;
        return place === null ? [] : [{ time, x: place.x, y: place.y }];
      });
      if (waypoints.length === 0) waypoints.push({ time: 0, x: 0, y: side === "A" ? -11 : 11 });
      const own = point.shots.flatMap((shot) => (shot.hitter.playerId === playerId ? contacts.get(shot.id) ?? [] : []));
      const motion = moverTrack({ forward: side === "A" ? 1 : -1, bones, waypoints, contacts: own }, frames);
      const valid = new Uint8Array(frames).fill(1);
      // A body the cameras lose for a moment, away from the player's own contacts.
      const rng = createRng(hashText(`${match.id}:${point.id}:${playerId}:motion`));
      if (rng.chance(0.2) && own.length === 0) valid.fill(0, Math.floor(frames * 0.5), Math.floor(frames * 0.5) + rng.int(8, 20));
      return rawTrack(motion, halfTurn, valid);
    };
    return { playerId, bones, track };
  }));
  const ball: RawTrack = { values: new Int16Array(frames * 3), valid: new Uint8Array(frames) };
  const metAt = (shot: Shot) => contacts.get(shot.id)?.ball ?? (shot.contact === null ? null : new Vector3(shot.contact.x, shot.contact.y, shot.contact.heightM ?? 0.9));
  point.shots.forEach((shot, i) => {
    const from = metAt(shot);
    if (from === null) return;
    const next = point.shots[i + 1];
    const begin = contacts.get(shot.id)?.time ?? shot.timeSec;
    const until = next === undefined ? begin + TAIL_SEC : (contacts.get(next.id)?.time ?? next.timeSec);
    const leg = ballLeg(paths.get(shot.id) ?? null, from, shot.landing, until - begin, next === undefined ? null : metAt(next));
    for (let frame = Math.ceil(begin * FPS); frame < frames && frame / FPS < until; frame++) {
      const at = leg(frame / FPS - begin);
      if (at === null) continue;
      ball.values.set([at.x, at.y, at.z].map((v, k) => Math.round(v * (halfTurn && k < 2 ? -1 : 1) * 500)), frame * 3);
      ball.valid[frame] = 1;
    }
  });
  return { frames, halfTurn, bodies, ball };
}

function demoClip(data: DemoMatch, point: Point): DemoClip | null {
  let clip = data.clips.get(point.id);
  if (clip === undefined) {
    clip = buildClip(data, point);
    data.clips.set(point.id, clip);
  }
  return clip;
}

const pack = (bytes: Uint8Array) => deflateSync(bytes, { level: 6 }).toString("base64");
const source = ({ match }: DemoMatch) => ({ estimationMode: match.source.estimationMode, fallbackReason: match.source.fallbackReason });

/** The demo `/points/{point_id}/motion` response, or null for an unknown match or point. */
export function demoPointMotion(matchId: string, pointId: string, mode: EstimationMode): PointMotion | null {
  const data = demoMatch(matchId, mode);
  const point = data?.match.points.find(({ id }) => id === pointId);
  if (!data || !point) return null;
  const clip = demoClip(data, point);
  const header = {
    source: source(data), generation: data.match.source.generation ?? "", motionVersion: BODY_MOTION_VERSION, pointId, clipId: point.media.clipId ?? point.id,
  } as const;
  if (clip === null) return { ...header, startFrame: null, endFrame: null, missingReason: "body_motion_requires_extraction", sequence: null };
  const people = new Map(data.match.sides.flatMap(({ id: side, players }) => players.map(({ id, displayName }) => [id, { displayName, side }] as const)));
  return {
    ...header, startFrame: 0, endFrame: clip.frames - 1, missingReason: null,
    sequence: {
      fps: FPS, frames: clip.frames, halfTurn: clip.halfTurn, courtEndSource: "pair_assignment",
      payload: pack(encodeMotionBlock(clip.bodies.map(({ track }) => track()), clip.ball, clip.frames)),
      tracks: clip.bodies.map(({ playerId, bones: { scale, jointOffsets } }, slot) => ({
        slot, body: { scale, jointOffsets },
        people: [{ startFrame: 0, endFrame: clip.frames, playerId, ...people.get(playerId)! }],
      })),
    },
  };
}

/** The demo `/shot-motions` response, or null for an unknown match or player. */
export function demoShotMotions(matchId: string, playerId: string, stroke: Stroke, mode: EstimationMode): ShotMotionSet | null {
  const data = demoMatch(matchId, mode);
  if (!data || !data.match.players.some(({ id }) => id === playerId)) return null;
  const shots: ShotMotionSet["shots"] = [];
  const missingReasonByShot: ShotMotionSet["missingReasonByShot"] = {};
  const blocks: Uint8Array[] = [];
  for (const point of data.match.points) {
    for (const shot of point.shots) {
      if (shot.hitter.playerId !== playerId || shot.stroke !== stroke) continue;
      const contact = data.contacts.get(shot.id);
      const clip = demoClip(data, point);
      const slot = clip?.bodies.findIndex((body) => body.playerId === playerId) ?? -1;
      if (!contact || clip === null || slot < 0) {
        missingReasonByShot[shot.id] = "body_not_placed";
        continue;
      }
      const at = contact.time * FPS;
      const first = Math.max(0, Math.ceil(at + WINDOW_SEC[0] * FPS));
      const end = Math.min(clip.frames, Math.floor(at + WINDOW_SEC[1] * FPS) + 1);
      const cut = ({ values, valid }: RawTrack): RawTrack => {
        const channels = values.length / clip.frames;
        return { values: values.slice(first * channels, end * channels), valid: valid.slice(first, end) };
      };
      const { bones, track } = clip.bodies[slot];
      blocks.push(encodeMotionBlock([cut(track())], cut(clip.ball), end - first));
      shots.push({
        shotId: shot.id, fps: FPS, frames: end - first, startFrame: first, contactIndex: at - first, contactTimeSource: "fit", halfTurn: clip.halfTurn, slot,
        body: { scale: bones.scale, jointOffsets: bones.jointOffsets },
      });
    }
  }
  return {
    source: source(data), generation: data.match.source.generation ?? "", motionVersion: BODY_MOTION_VERSION, playerId, stroke,
    unavailableReason: null, windowSec: [...WINDOW_SEC], shots, missingReasonByShot, payload: pack(Buffer.concat(blocks)),
  };
}
