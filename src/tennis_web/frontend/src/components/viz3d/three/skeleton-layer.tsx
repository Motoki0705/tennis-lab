"use client";

import { useThree } from "@react-three/fiber";
import { useEffect, useLayoutEffect, useMemo, useRef } from "react";
import * as THREE from "three";

import type { CourtVec3 } from "@/lib/viz3d/coords";
import { BALL_RADIUS_M } from "@/lib/viz3d/coords";
import { STAGE } from "@/lib/viz3d/palette";
import {
  ballTrail,
  headCenter,
  hipCenter,
  limbSide,
  type PoseSequence,
  sampleBall,
  samplePose,
  SKELETONS,
  type SkeletonDef,
  visibleGhostTimes,
} from "@/lib/viz3d/skeleton";

const joint = new THREE.SphereGeometry(1, 14, 10);
const bone = new THREE.CylinderGeometry(1, 1, 1, 10, 1);
const UP = new THREE.Vector3(0, 1, 0);
/** The ball is drawn larger than life (r = 0.033 m) so it can be found next to the body. */
const BALL_DRAW_RADIUS = Math.max(BALL_RADIUS_M, 0.06);

function boneMatrix(a: CourtVec3, b: CourtVec3, radius: number, out: THREE.Matrix4) {
  const start = new THREE.Vector3(...a);
  const end = new THREE.Vector3(...b);
  const dir = end.clone().sub(start);
  const length = dir.length();
  const q = new THREE.Quaternion().setFromUnitVectors(UP, dir.normalize());
  return out.compose(start.add(end).multiplyScalar(0.5), q, new THREE.Vector3(radius, length, radius));
}

/**
 * One skeleton at time `t`: joints as spheres and bones as cylinders, in the
 * sequence's colour (left limbs darker, so the racket arm reads at a glance),
 * and the head as one sphere. Missing joints and their bones are not drawn.
 */
export function SkeletonFigure({ sequence, time, ghostTimes = [] }: { sequence: PoseSequence; time: number; ghostTimes?: readonly number[] }) {
  const invalidate = useThree((s) => s.invalidate);
  const def = SKELETONS[sequence.skeleton];
  const jointsRef = useRef<THREE.InstancedMesh>(null);
  const bonesRef = useRef<THREE.InstancedMesh>(null);
  const ballRef = useRef<THREE.Mesh>(null);
  const shadowRef = useRef<THREE.Mesh>(null);

  const colors = useMemo(() => {
    const base = new THREE.Color(sequence.color);
    return {
      center: base.clone().lerp(new THREE.Color("#ffffff"), 0.15),
      right: base.clone(),
      left: base.clone().lerp(new THREE.Color("#000000"), 0.35),
      joint: new THREE.Color("#f4f7f6"),
    };
  }, [sequence.color]);

  useLayoutEffect(() => {
    const pose = samplePose(sequence, time);
    const jm = jointsRef.current;
    const bm = bonesRef.current;
    if (!jm || !bm) return;
    const m = new THREE.Matrix4();
    let j = 0;
    let b = 0;
    if (pose) {
      const headJoints = new Set(def.head);
      const place = (p: CourtVec3, r: number, color: THREE.Color) => {
        m.compose(new THREE.Vector3(...p), new THREE.Quaternion(), new THREE.Vector3(r, r, r));
        jm.setMatrixAt(j, m);
        jm.setColorAt(j, color);
        j += 1;
      };
      pose.joints.forEach((p, i) => {
        if (p && !headJoints.has(i)) place(p, 0.032, colors.joint);
      });
      const head = headCenter(def, pose.joints);
      if (head) place(head, 0.1, colors.center);
      for (const [from, to] of def.bones) {
        const a = pose.joints[from];
        const c = pose.joints[to];
        if (!a || !c) continue;
        bm.setMatrixAt(b, boneMatrix(a, c, 0.026, m));
        bm.setColorAt(b, colors[limbSide(def, to)]);
        b += 1;
      }
    }
    for (const mesh of [jm, bm]) {
      mesh.count = mesh === jm ? j : b;
      mesh.instanceMatrix.needsUpdate = true;
      if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
      mesh.computeBoundingSphere();
    }
    const ball = sampleBall(sequence, time);
    if (ballRef.current) {
      ballRef.current.visible = ball !== null;
      if (ball) ballRef.current.position.set(...ball);
    }
    const hips = pose ? hipCenter(def, pose.joints) : null;
    if (shadowRef.current) {
      shadowRef.current.visible = hips !== null;
      if (hips) shadowRef.current.position.set(hips[0], hips[1], 0.006);
    }
    invalidate();
  }, [sequence, time, def, colors, invalidate]);

  const capacity = def.joints.length + 1;
  return (
    <group name={`skeleton-${sequence.id}`}>
      <mesh ref={shadowRef} renderOrder={1}>
        <circleGeometry args={[0.45, 32]} />
        <meshBasicMaterial color="#000000" transparent opacity={0.28} depthWrite={false} />
      </mesh>
      <instancedMesh ref={bonesRef} args={[bone, undefined, capacity]}>
        <meshStandardMaterial roughness={0.55} metalness={0.05} />
      </instancedMesh>
      <instancedMesh ref={jointsRef} args={[joint, undefined, capacity]}>
        <meshStandardMaterial roughness={0.5} metalness={0.05} />
      </instancedMesh>
      <mesh ref={ballRef}>
        <sphereGeometry args={[BALL_DRAW_RADIUS, 16, 12]} />
        <meshStandardMaterial color="#e8f25c" emissive="#6b7114" roughness={0.4} />
      </mesh>
      <BallTrail sequence={sequence} time={time} />
      {visibleGhostTimes(sequence, ghostTimes, time).map((t) => (
        <GhostFigure key={t} sequence={sequence} time={t} def={def} />
      ))}
    </group>
  );
}

/**
 * The ball's path up to `time` as thin lines, broken at every frame without a
 * ball (`ballTrail`); a ball seen in a single frame is a dot.
 */
function BallTrail({ sequence, time }: { sequence: PoseSequence; time: number }) {
  const invalidate = useThree((s) => s.invalidate);
  const [line, dots] = useMemo(
    () => [
      new THREE.LineSegments(new THREE.BufferGeometry(), new THREE.LineBasicMaterial({ color: "#e8f25c", transparent: true, opacity: 0.55 })),
      new THREE.Points(new THREE.BufferGeometry(), new THREE.PointsMaterial({ color: "#e8f25c", size: 5, sizeAttenuation: false, transparent: true, opacity: 0.75 })),
    ],
    [],
  );
  useEffect(
    () => () => {
      for (const object of [line, dots]) {
        object.geometry.dispose();
        (object.material as THREE.Material).dispose();
      }
    },
    [line, dots],
  );
  useLayoutEffect(() => {
    // Segment pairs within each run, never across a missing frame; single-frame runs as dots.
    const segments: number[] = [];
    const single: number[] = [];
    for (const run of ballTrail(sequence, time)) {
      if (run.length === 1) single.push(...run[0]);
      for (let k = 1; k < run.length; k++) segments.push(...run[k - 1], ...run[k]);
    }
    line.geometry.setAttribute("position", new THREE.Float32BufferAttribute(segments, 3));
    line.geometry.computeBoundingSphere();
    dots.geometry.setAttribute("position", new THREE.Float32BufferAttribute(single, 3));
    dots.geometry.computeBoundingSphere();
    invalidate();
  }, [line, dots, sequence, time, invalidate]);
  return (
    <>
      <primitive object={line} />
      <primitive object={dots} />
    </>
  );
}

/**
 * A faint stick figure at a fixed time (e.g. the contact), for comparing
 * positions in the swing: bones between present joints, and every present
 * joint as a dot (a joint whose neighbours are missing still shows).
 */
function GhostFigure({ sequence, time, def }: { sequence: PoseSequence; time: number; def: SkeletonDef }) {
  const { bones, joints } = useMemo(() => {
    const pose = samplePose(sequence, time);
    const bonePositions: number[] = [];
    const jointPositions: number[] = [];
    if (pose) {
      for (const [a, b] of def.bones) {
        const pa = pose.joints[a];
        const pb = pose.joints[b];
        if (pa && pb) bonePositions.push(...pa, ...pb);
      }
      for (const p of pose.joints) if (p) jointPositions.push(...p);
    }
    const geometry = (positions: number[]) => new THREE.BufferGeometry().setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
    return { bones: geometry(bonePositions), joints: geometry(jointPositions) };
  }, [sequence, time, def]);
  useEffect(
    () => () => {
      bones.dispose();
      joints.dispose();
    },
    [bones, joints],
  );
  return (
    <>
      <lineSegments geometry={bones}>
        <lineBasicMaterial color={STAGE.ink} transparent opacity={0.3} depthWrite={false} />
      </lineSegments>
      <points geometry={joints}>
        <pointsMaterial color={STAGE.ink} size={4} sizeAttenuation={false} transparent opacity={0.4} depthWrite={false} />
      </points>
    </>
  );
}
