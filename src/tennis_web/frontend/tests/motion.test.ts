/**
 * Reading `body_motion.v1` in the browser: the bytes against the file the
 * backend's encoder wrote, the figure's joints, the time between two frames,
 * and the hitter's own frame.
 */
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import test from "node:test";
import { deflateSync } from "node:zlib";

import rigDescriptor from "../public/body/body.json";
import { checkPointMotion, checkShotMotions, MotionGenerationMismatch, type PointMotion } from "../src/lib/contract/motion";
import { demoMatches } from "../src/lib/demo/generate";
import { demoPointMotion, demoShotMotions, encodeMotionBlock } from "../src/lib/demo/motion";
import { demoShotPosePage } from "../src/lib/demo/shot-poses";
import { BODY_JOINTS, type BodyTrack, decodeMotionBlock, inflatePayload, motionBlockBytes } from "../src/lib/motion/block";
import { ballSteps, ballTrail, bodySteps, personAt, pointClip, sampleBall, shotClips } from "../src/lib/motion/clip";
import { contactJoints, hitterFrame, originAt, toHitter } from "../src/lib/motion/hitter-frame";
import { emptyPose, JOINT, jointPositions, parseRig, type RigDescriptor, samplePose } from "../src/lib/motion/rig";

/** One block of two players and the ball, written by `test_body_motion.py`, with the numbers that went in. */
interface Golden {
  players: number;
  frames: number;
  payload: string;
  values: { root: number[][][]; rotations: number[][][][]; valid: boolean[][]; ball: number[][]; ballValid: boolean[] };
}
const GOLDEN = JSON.parse(readFileSync(new URL("../../tests/body-motion-block.json", import.meta.url), "utf8")) as Golden;

const close = (actual: number, expected: number, within = 1e-5, what = "") => assert.ok(Math.abs(actual - expected) <= within, `${what} ${actual} is not ${expected}`);

/** The rotation matrix of a quaternion, by rows. */
function matrix([x, y, z, w]: ArrayLike<number> & Iterable<number>): number[] {
  return [
    1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
    2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
    2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y),
  ];
}
/** The rotation matrix of a rotation vector (Rodrigues), without quaternions. */
function rodrigues([x, y, z]: readonly number[]): number[] {
  const angle = Math.hypot(x, y, z);
  const [s, c] = angle < 1e-12 ? [1, 0.5] : [Math.sin(angle) / angle, (1 - Math.cos(angle)) / (angle * angle)];
  const k = [0, -z, y, z, 0, -x, -y, x, 0];
  return k.map((value, i) => {
    const [row, column] = [Math.floor(i / 3), i % 3];
    const squared = [0, 1, 2].reduce((sum, m) => sum + k[row * 3 + m] * k[m * 3 + column], 0);
    return (row === column ? 1 : 0) + s * value + c * squared;
  });
}

test("a block written by the backend is read back value by value, masks included", async () => {
  const bytes = await inflatePayload(GOLDEN.payload);
  const { players, frames, values } = GOLDEN;
  assert.equal(bytes.length, motionBlockBytes(players, frames));
  const block = decodeMotionBlock(bytes, 0, players, frames, false);
  for (let player = 0; player < players; player++) {
    const { root, joints, valid } = block.bodies[player];
    assert.deepEqual([...valid].map(Boolean), values.valid[player]);
    for (let frame = 0; frame < frames; frame++) {
      values.root[player][frame].forEach((steps, k) => close(root[frame * 3 + k], steps / 1000, 1e-5, "root"));
      for (let joint = 0; joint < BODY_JOINTS; joint++) {
        const at = (frame * BODY_JOINTS + joint) * 4;
        const expected = rodrigues(values.rotations[player][frame][joint].map((steps) => steps / 4096));
        matrix(joints.subarray(at, at + 4)).forEach((value, i) => close(value, expected[i], 1e-5, "rotation"));
      }
    }
  }
  assert.deepEqual([...block.ballValid].map(Boolean), values.ballValid);
  values.ball.flat().forEach((steps, i) => close(block.ball[i], steps / 500, 1e-4, "ball"));
});

test("half a turn brings positions and the pelvis to the other end and leaves the other joints alone", async () => {
  const bytes = await inflatePayload(GOLDEN.payload);
  const [plain, turned] = [false, true].map((halfTurn) => decodeMotionBlock(bytes, 0, GOLDEN.players, GOLDEN.frames, halfTurn));
  const sign = [-1, -1, 1];
  turned.ball.forEach((value, i) => close(value, plain.ball[i] * sign[i % 3]));
  turned.bodies.forEach((body, player) => {
    body.root.forEach((value, i) => close(value, plain.bodies[player].root[i] * sign[i % 3]));
    for (let q = 0; q < body.joints.length; q += 4) {
      const [before, after] = [plain.bodies[player].joints, body.joints].map((joints) => matrix(joints.subarray(q, q + 4)));
      const pelvis = (q / 4) % BODY_JOINTS === 0;
      after.forEach((value, i) => close(value, before[i] * (pelvis ? sign[Math.floor(i / 3)] : 1), 1e-5, "rotation"));
    }
  });
});

test("bytes that do not hold their bodies and frames are refused", async () => {
  const bytes = await inflatePayload(GOLDEN.payload);
  assert.throws(() => decodeMotionBlock(bytes, 0, GOLDEN.players, GOLDEN.frames + 1, false), /shorter/);
  assert.throws(() => decodeMotionBlock(bytes, 1, GOLDEN.players, GOLDEN.frames, false), /shorter/);
  const mask = bytes.slice();
  mask[bytes.length - 1] = 2;
  assert.throws(() => decodeMotionBlock(mask, 0, GOLDEN.players, GOLDEN.frames, false), /mask/);
});

// ---- The figure ------------------------------------------------------------

const DESCRIPTOR = rigDescriptor as unknown as RigDescriptor;
const payload = readFileSync(new URL(`../public/body/${DESCRIPTOR.payload.file}`, import.meta.url));
const rig = parseRig(DESCRIPTOR, payload.buffer.slice(payload.byteOffset, payload.byteOffset + payload.byteLength) as ArrayBuffer);

/** The bones of the rest pose: the offset of every joint from its parent. */
const REST = {
  scale: 1,
  jointOffsets: rig.joints.map((joint, i) => (rig.parents[i] < 0 ? [0, 0, 0] : joint.map((value, k) => value - rig.joints[rig.parents[i]][k]))),
};
const still = () => Float32Array.from({ length: BODY_JOINTS * 4 }, (_, i) => (i % 4 === 3 ? 1 : 0));

test("the shipped figure is the file its descriptor names, a closed mesh on the ground with whole weights", () => {
  assert.equal(createHash("sha256").update(payload).digest("hex"), DESCRIPTOR.payload.sha256);
  const vertices = rig.positions.length / 3;
  assert.equal(rig.skinIndices.length, vertices * 4);
  for (let vertex = 0; vertex < vertices; vertex++) {
    assert.equal(rig.skinWeights.subarray(vertex * 4, vertex * 4 + 4).reduce((sum, value) => sum + value, 0), 255);
    assert.ok(rig.skinIndices.subarray(vertex * 4, vertex * 4 + 4).every((joint) => joint < BODY_JOINTS));
  }
  // Every edge belongs to two triangles in opposite directions, so no light falls into the body.
  const edges = new Set<number>();
  for (let i = 0; i < rig.indices.length; i += 3) {
    for (const [a, b] of [[0, 1], [1, 2], [2, 0]]) {
      const edge = rig.indices[i + a] * vertices + rig.indices[i + b];
      assert.ok(!edges.has(edge));
      edges.add(edge);
    }
  }
  assert.ok([...edges].every((edge) => edges.has((edge % vertices) * vertices + Math.floor(edge / vertices))));
  assert.throws(() => parseRig(DESCRIPTOR, new ArrayBuffer(8)), /size/);
});

test("the joints of the rest pose are the rig's, and turning the pelvis turns all of them about it", () => {
  const rest = jointPositions(rig, REST, [0, 0, 0], still());
  const pelvis = rig.joints[0];
  for (let joint = 0; joint < BODY_JOINTS; joint++) {
    for (let k = 0; k < 3; k++) close(rest[joint * 3 + k] - rest[k], rig.joints[joint][k] - pelvis[k], 1e-6, `joint ${joint}`);
  }
  // A quarter turn about the rig's up axis: its left (+x) goes to its back (-z).
  const pose = still();
  pose.set([0, Math.SQRT1_2, 0, Math.SQRT1_2]);
  const turned = jointPositions(rig, REST, [2, 3, 1], pose);
  for (let joint = 1; joint < BODY_JOINTS; joint++) {
    const [x, y, z] = [0, 1, 2].map((k) => rest[joint * 3 + k] - rest[k]);
    [z, y, -x].forEach((value, k) => close(turned[joint * 3 + k] - turned[k], value, 1e-5, `joint ${joint}`));
  }
});

function track(frames: { root: [number, number, number]; pelvis: [number, number, number, number]; valid: boolean }[]): BodyTrack {
  const joints = new Float32Array(frames.length * BODY_JOINTS * 4);
  frames.forEach(({ pelvis }, frame) => {
    joints.set(still(), frame * BODY_JOINTS * 4);
    joints.set(pelvis, frame * BODY_JOINTS * 4);
  });
  return { root: Float32Array.from(frames.flatMap(({ root }) => root)), joints, valid: Uint8Array.from(frames, ({ valid }) => Number(valid)) };
}

test("a pose between two frames lies between them, and a frame without a body is never bridged", () => {
  const about = (angle: number): [number, number, number, number] => [0, 0, Math.sin(angle / 2), Math.cos(angle / 2)];
  const motion = track([
    { root: [0, 0, 1], pelvis: about(0.1), valid: true },
    // The same rotation as 0.3 rad, written with the opposite sign: the shorter way is still 0.2 rad.
    { root: [0.2, 0, 1], pelvis: about(0.3).map((v) => -v) as [number, number, number, number], valid: true },
    { root: [9, 9, 9], pelvis: about(0), valid: false },
    { root: [1, 0, 1], pelvis: about(1), valid: true },
  ]);
  const pose = emptyPose();
  const steps = bodySteps(motion);
  assert.deepEqual([...steps], [1, 0, 0, 0]);
  assert.ok(samplePose(motion, steps, 0.25, pose));
  close(pose.root[0], 0.05);
  const [x, , , , ] = matrix(pose.joints.subarray(0, 4));
  close(x, Math.cos(0.15), 1e-5);
  // Towards the missing frame the last placed one is kept, then nothing is shown.
  assert.ok(samplePose(motion, steps, 1.4, pose));
  close(pose.root[0], 0.2);
  assert.equal(samplePose(motion, steps, 1.6, pose), false);
  assert.equal(samplePose(motion, steps, 2.4, pose), false);
  assert.ok(samplePose(motion, steps, 2.6, pose));
  close(pose.root[0], 1);
});

test("a figure never glides from one person to the next one in its place", () => {
  const motion = track([0, 1, 5, 6].map((x) => ({ root: [x, 0, 1], pelvis: [0, 0, 0, 1], valid: true })));
  // B takes the track over from A at frame 2; nobody is named at frame 3.
  const people = [{ startFrame: 0, endFrame: 2, playerId: "A" }, { startFrame: 2, endFrame: 3, playerId: "B" }].map((part) => ({ ...part, displayName: null, side: null }));
  const steps = bodySteps(motion, people);
  assert.deepEqual([...steps], [1, 0, 0, 0]);
  const pose = emptyPose();
  for (const [position, x] of [[0.5, 0.5], [1.4, 1], [1.6, 5], [2.4, 5], [2.6, 6]]) {
    assert.ok(samplePose(motion, steps, position, pose));
    close(pose.root[0], x, 1e-5, `at ${position}`);
  }
});

test("the ball follows the frames it was seen on; a gap and a jump are not flown through", () => {
  const clip = {
    fps: 60, ballValid: Uint8Array.from([1, 1, 0, 1, 1]),
    // 0.5 m a frame is 30 m/s; the last step of 3 m would be 180 m/s.
    ball: Float32Array.from([[0, 0, 1], [0, 0.5, 1], [7, 7, 7], [0, 1.5, 1], [0, 4.5, 1]].flat()),
  };
  const steps = ballSteps(clip);
  assert.deepEqual([...steps], [1, 0, 0, 0, 0]);
  const spot = new Float32Array(3);
  assert.ok(sampleBall(clip, steps, 0.5, spot));
  close(spot[1], 0.25);
  assert.ok(sampleBall(clip, steps, 1.3, spot));
  close(spot[1], 0.5);
  assert.equal(sampleBall(clip, steps, 2, spot), false);
  assert.ok(sampleBall(clip, steps, 3.4, spot));
  close(spot[1], 1.5);
});

test("a trail ends at the drawn ball and starts anew after a gap or a jump", () => {
  const clip = {
    fps: 60, ballValid: Uint8Array.from([1, 1, 1, 1, 0, 1]),
    // Two frames of flight, a jump of 9 m, two more, a gap.
    ball: Float32Array.from([[0, 0, 1], [0, 0.5, 1], [0, 9.5, 1], [0, 10, 1], [7, 7, 7], [0, 11, 1]].flat()),
  };
  const steps = ballSteps(clip);
  assert.deepEqual([...steps], [1, 0, 1, 0, 0, 0]);
  const y = (position: number, seconds = 1) => ballTrail(clip, steps, position, seconds).map(({ at }) => at[1]);
  assert.deepEqual(y(0.5), [0, 0.25]);
  assert.deepEqual(y(1), [0, 0.5]);
  // Before the jump the ball waits at its last frame; past the middle it is at the next one, without a line between them.
  assert.deepEqual(y(1.4), [0, 0.5]);
  assert.deepEqual(y(1.6), [9.5]);
  assert.deepEqual(y(2.5), [9.5, 9.75]);
  assert.deepEqual(y(4), []);
  assert.deepEqual(y(5), [11]);
  // Only the frames of the asked time are kept, and each says when it was.
  assert.deepEqual(y(3, 0.5 / 60), [10]);
  assert.deepEqual(ballTrail(clip, steps, 2.5, 1).map(({ frame }) => frame), [2, 2.5]);
});

// ---- The demo's answers, end to end ----------------------------------------

const match = demoMatches()[0];
const generation = match.source.generation!;

test("a point's motion keeps every player apart and places a hitter at the ball at the contact", async () => {
  const point = match.points.find(({ shots }) => shots.length >= 4)!;
  const answer = demoPointMotion(match.id, point.id, "best_estimate")!;
  checkPointMotion(answer, point.id, generation);
  const clip = (await pointClip(answer))!;
  assert.equal(clip.tracks.length, 4);
  const poses = new Map(demoShotPosePage(match.id, 0, 100_000)!.rows.map((row) => [row.shotId, row]));
  let met = 0;
  for (const shot of point.shots) {
    const form = poses.get(shot.id)?.contactForm;
    const frame = Math.round(shot.timeSec * clip.fps);
    const hitter = clip.tracks.find(({ people }) => personAt(people, frame)?.playerId === shot.hitter.playerId);
    if (!form || !hitter?.bones) continue;
    const pose = emptyPose();
    assert.ok(samplePose(hitter.motion, bodySteps(hitter.motion, hitter.people), frame, pose));
    const joints = jointPositions(rig, hitter.bones, pose.root, pose.joints);
    const hips = [0, 1].map((k) => (joints[JOINT.leftHip * 3 + k] + joints[JOINT.rightHip * 3 + k]) / 2);
    assert.ok(Math.hypot(hips[0] - form.hip[0], hips[1] - form.hip[1]) < 0.35, `${shot.id}: the hips stand ${hips} for ${form.hip}`);
    met++;
  }
  assert.ok(met >= 3);
  // The answer names its point and generation, and lists its people in order.
  assert.throws(() => checkPointMotion(answer, "other", generation), /received/);
  assert.throws(() => checkPointMotion(answer, point.id, "other"), MotionGenerationMismatch);
  const unordered = structuredClone(answer) as PointMotion;
  unordered.sequence!.tracks[0].people.push({ ...unordered.sequence!.tracks[0].people[0] });
  assert.throws(() => checkPointMotion(unordered, point.id, generation), /out of order/);
  const cut = structuredClone(answer) as PointMotion;
  cut.sequence!.frames -= 1;
  await assert.rejects(pointClip(cut), /wrong size/);
});

test("in the hitter's frame the ball is met at its measured distance from the hips, from either end and mirrored", async () => {
  const rows = demoShotPosePage(match.id, 0, 100_000)!.rows;
  const seen = { near: 0, far: 0 };
  for (const player of match.players) {
    const set = demoShotMotions(match.id, player.id, "forehand", "best_estimate")!;
    checkShotMotions(set, player.id, "forehand", generation);
    const clips = await shotClips(set);
    assert.deepEqual([...clips.keys()], set.shots.map(({ shotId }) => shotId));
    for (const [shotId, clip] of clips) {
      const form = rows.find((row) => row.shotId === shotId)!.contactForm;
      const frame = hitterFrame(rig, clip, form ? [form.hip[0], form.hip[1]] : null);
      if (!form) continue;
      assert.equal(frame.forward, form.hip[1] < 0 ? 1 : -1);
      const ball = toHitter(frame.forward, false, originAt(frame, clip.contact), form.ball);
      close(ball[1], form.frontM, 2e-3, `${shotId} front`);
      close(Math.abs(ball[0]), form.sideM, 2e-3, `${shotId} side`);
      close(ball[2], form.heightM, 2e-3, `${shotId} height`);
      assert.deepEqual(toHitter(frame.forward, true, originAt(frame, clip.contact), form.ball), [-ball[0], ball[1], ball[2]]);
      // The drawn hips stand over the origin and face the net.
      const joints = contactJoints(rig, clip, frame, false);
      const across = joints[JOINT.rightHip * 3] - joints[JOINT.leftHip * 3];
      assert.ok(Math.hypot((joints[JOINT.leftHip * 3] + joints[JOINT.rightHip * 3]) / 2, (joints[JOINT.leftHip * 3 + 1] + joints[JOINT.rightHip * 3 + 1]) / 2) < 0.35);
      assert.ok(across > -0.2, `${shotId}: the right hip is on the right`);
      seen[frame.forward === 1 ? "near" : "far"]++;
    }
  }
  assert.ok(seen.near > 5 && seen.far > 5);
});

test("the demo writes blocks as the backend does: they come back unchanged through the decoder", () => {
  const frames = 5;
  // Steps larger than half the 16-bit range wrap around, as in the backend.
  const values = Int16Array.from({ length: frames * 69 }, (_, i) => ((i * 9973) % 65536) - 32768);
  const ball = Int16Array.from({ length: frames * 3 }, (_, i) => (i % 2 ? 32767 : -32768) + (i % 2 ? -i : i));
  const valid = Uint8Array.from([1, 0, 1, 1, 0]);
  const block = decodeMotionBlock(encodeMotionBlock([{ values, valid }], { values: ball, valid }, frames), 0, 1, frames, false);
  assert.deepEqual([...block.bodies[0].valid], [...valid]);
  for (let frame = 0; frame < frames; frame++) {
    for (let k = 0; k < 3; k++) {
      close(block.bodies[0].root[frame * 3 + k], values[frame * 69 + k] / 1000, 1e-5);
      close(block.ball[frame * 3 + k], ball[frame * 3 + k] / 500, 1e-4);
    }
  }
});

test("a swing whose body is missing at the contact has no clip; the others of its set keep theirs", async () => {
  const frames = 5;
  const [values, ball] = [new Int16Array(frames * 69), { values: new Int16Array(frames * 3), valid: new Uint8Array(frames).fill(1) }];
  const swings = { whole: [1, 1, 1, 1, 1], elsewhere: [0, 1, 1, 1, 0], atContact: [1, 1, 0, 1, 1] };
  const blocks = Object.values(swings).map((valid) => encodeMotionBlock([{ values, valid: Uint8Array.from(valid) }], ball, frames));
  const set = demoShotMotions(match.id, match.players[0].id, "forehand", "best_estimate")!;
  const shots = Object.keys(swings).map((shotId) => ({ ...set.shots[0], shotId, frames, contactIndex: 2.2, halfTurn: false }));
  const clips = await shotClips({ ...set, shots, payload: deflateSync(Buffer.concat(blocks)).toString("base64") });
  assert.deepEqual([...clips.keys()], ["whole", "elsewhere"]);
});

test("a set without shots has no clips, and an unknown match or point no motion", async () => {
  const [player] = match.players;
  const set = demoShotMotions(match.id, player.id, "forehand", "best_estimate")!;
  assert.equal((await shotClips({ ...set, shots: [], payload: "" })).size, 0);
  assert.throws(() => checkShotMotions({ ...set, unavailableReason: "shot_pose_requires_extraction" }, player.id, "forehand", generation), /lists shots/);
  assert.equal(demoShotMotions("missing", player.id, "forehand", "best_estimate"), null);
  assert.deepEqual(demoShotMotions(match.id, "missing", "forehand", "best_estimate")!.shots, []);
  assert.equal(demoPointMotion(match.id, "missing", "best_estimate"), null);
});
