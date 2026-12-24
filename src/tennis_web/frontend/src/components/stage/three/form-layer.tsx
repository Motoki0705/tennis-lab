"use client";

import { useFrame, useThree } from "@react-three/fiber";
import { useEffect, useLayoutEffect, useMemo, useRef } from "react";
import * as THREE from "three";

import type { PlayerCard } from "@/lib/analysis/players";
import { ballSteps, sampleBall, type ShotClip } from "@/lib/motion/clip";
import { contactJoints, type HitterFrame, hitterFrame, originAt, toHitter } from "@/lib/motion/hitter-frame";
import { emptyPose, JOINT, jointPositions, samplePose } from "@/lib/motion/rig";
import type { Vec3 } from "@/lib/stage/camera";
import { outfitOf } from "@/lib/stage/cast";
import type { PlaybackClock } from "@/lib/stage/clock";
import { type ActorMarks, actorMarks, actorOffset, type FormActor, type FormLayout, type FormScene, type FormViewId, showsCloud } from "@/lib/stage/form-scene";
import { STAGE } from "@/lib/stage/palette";

import type { LabelBoard } from "../labels";
import { Dots } from "./dots";
import { Figure } from "./figure";
import { nearestRibbon, type Ribbon, ribbonGeometry, Ribbons, Trail } from "./ribbons";
import type { RigAsset } from "./rig-asset";

/** Two swings on one clock; its time is the seconds from the contact. */
export interface Swing {
  clock: PlaybackClock;
  /** By actor of the scene; null for a shot without a body motion. */
  clips: (ShotClip | null)[];
}

const TRAIL_SEC = 0.4;
const BALL_RADIUS = 0.04;
/** The marks belong to the contact: they are full this close to it, in seconds, and faint elsewhere. */
const AT_CONTACT_SEC = 0.02;
const COLOR = { a: STAGE.accent, b: STAGE.other };
const ball = new THREE.SphereGeometry(BALL_RADIUS, 24, 16);

/** The dashes of a line, so that the second figure's lines differ by more than their colour. */
function dashes(points: readonly Vec3[], on = 0.035, off = 0.028): Vec3[][] {
  const out: Vec3[][] = [];
  for (let i = 1; i < points.length; i++) {
    const [a, b] = [points[i - 1], points[i]];
    const length = Math.hypot(b[0] - a[0], b[1] - a[1], b[2] - a[2]);
    const at = (d: number): Vec3 => [a[0] + ((b[0] - a[0]) * d) / length, a[1] + ((b[1] - a[1]) * d) / length, a[2] + ((b[2] - a[2]) * d) / length];
    if (length <= on * 1.5) out.push([a, b]);
    else for (let d = 0; d < length; d += on + off) out.push([at(d), at(Math.min(length, d + on))]);
  }
  return out;
}

/** The path without the shake of single frames, for a trail seen from close by; its ends stay. */
function calm(points: readonly Vec3[]): Vec3[] {
  let path = [...points];
  for (let round = 0; round < 3; round++) {
    path = path.map((point, i) => (i === 0 || i === path.length - 1 ? point
      : [0, 1, 2].map((k) => (path[i - 1][k] + 2 * point[k] + path[i + 1][k]) / 4) as unknown as Vec3));
  }
  return path;
}

interface Entry {
  actor: FormActor;
  clip: ShotClip | null;
  frame: HitterFrame | null;
  offset: readonly [number, number];
}

const shifted = ([x, y, z]: Vec3, [dx, dy]: readonly [number, number]): Vec3 => [x + dx, y + dy, z];

/** One figure with its ball, driven by the clock. */
function useActor(asset: RigAsset, entry: Entry, card: PlayerCard | null, solid: boolean, size: { width: number; height: number }) {
  const { actor, clip } = entry;
  const figure = useMemo(() => new Figure(asset.rig, asset.geometry), [asset]);
  useEffect(() => () => figure.dispose(), [figure]);
  useLayoutEffect(() => {
    if (clip) figure.setBones(clip.bones);
  }, [figure, clip]);
  useLayoutEffect(() => {
    figure.setLook({ outfit: outfitOf(card, actor.key === "a"), rim: solid ? 0.5 : 1, rimColor: solid ? "#a5ecdf" : STAGE.other, ghost: !solid });
  }, [figure, card, actor.key, solid]);
  const color = COLOR[actor.key];
  const trail = useMemo(() => new Trail(64, new THREE.Color(color), { width: actor.key === "a" ? 6 : 4, opacity: actor.key === "a" ? 0.8 : 0.5, tail: 1 }), [color, actor.key]);
  useEffect(() => () => trail.dispose(), [trail]);
  useLayoutEffect(() => trail.ribbons.setResolution(size.width, size.height), [trail, size]);
  const steps = useMemo(() => (clip ? ballSteps(clip) : null), [clip]);
  return { figure, trail, steps, pose: useMemo(() => emptyPose(), []), group: useRef<THREE.Group>(null), ball: useRef<THREE.Mesh>(null), color };
}

/** Two shots of a stroke at the same moment of the swing, with the lines of the chosen measure. */
export function FormLayer({ asset, scene, swing, players, view, layout, coarse, board, onPick }: {
  asset: RigAsset;
  scene: FormScene;
  swing: Swing;
  players: readonly PlayerCard[];
  view: FormViewId;
  layout: FormLayout;
  coarse: boolean;
  board: LabelBoard;
  onPick: (key: "a" | "b", shotId: string) => void;
}) {
  const { gl, camera, size, viewport, invalidate } = useThree();
  const { clock, clips } = swing;
  const entries = useMemo(() => scene.actors.map((actor, i): Entry => ({
    actor, clip: clips[i], frame: clips[i] && hitterFrame(asset.rig, clips[i], actor.shot.contact?.hips ?? null), offset: actorOffset(layout, view, scene.contactSide, actor.key),
  })), [asset, scene.actors, scene.contactSide, clips, layout, view]);
  const card = (actor: FormActor | undefined) => players.find(({ id }) => id === actor?.playerId) ?? null;
  const first = useActor(asset, entries[0], card(entries[0].actor), true, size);
  const second = useActor(asset, entries[1] ?? entries[0], card((entries[1] ?? entries[0]).actor), layout === "beside", size);
  const shown = useMemo(() => [first, second].slice(0, entries.length), [first, second, entries.length]);

  const marks = useMemo(() => entries.map(({ actor, clip, frame }): ActorMarks => {
    const joints = clip && frame ? contactJoints(asset.rig, clip, frame, actor.mirrored) : null;
    return actorMarks(scene.measure, actor, joints);
  }), [entries, asset, scene.measure]);

  const lines = useMemo(() => {
    const ribbons = entries.flatMap(({ actor, offset }, i) => marks[i].lines.flatMap(({ points, kind }): Ribbon[] => {
      const placed = points.map((point) => shifted(point, offset));
      const parts = actor.key === "a" && kind === "measure" ? [placed] : dashes(placed);
      return parts.map((part) => ({ id: actor.key, points: part, color: COLOR[actor.key], strength: kind === "measure" ? 1 : 0.42 }));
    }));
    if (ribbons.length === 0) return null;
    const geometry = ribbonGeometry(ribbons);
    const parts = [new Ribbons(geometry, { width: 12, opacity: 0.25, tail: 0, glow: true }), new Ribbons(geometry, { width: 4, opacity: 1, tail: 0 })];
    for (const { mesh } of parts) {
      // The marks are read through the body, as on an X-ray.
      mesh.material.depthTest = false;
      mesh.renderOrder = 9;
    }
    return { geometry, parts };
  }, [entries, marks]);
  useEffect(() => () => {
    lines?.geometry.dispose();
    lines?.parts.forEach((part) => part.dispose());
  }, [lines]);

  const dots = useMemo(() => ({
    clouds: [
      new Dots({ color: COLOR.a, size: 8, opacity: 0.34, hollow: 0, order: 3 }),
      new Dots({ color: COLOR.b, size: 9, opacity: 0.4, hollow: 0.34, order: 3 }),
    ],
    contacts: [
      new Dots({ color: COLOR.a, size: 17, opacity: 1, hollow: 0, order: 11 }),
      new Dots({ color: COLOR.b, size: 19, opacity: 1, hollow: 0.3, order: 10 }),
    ],
  }), []);
  useEffect(() => () => [...dots.clouds, ...dots.contacts].forEach((part) => part.dispose()), [dots]);
  const crowd = showsCloud(scene.measure);
  useLayoutEffect(() => {
    [0, 1].forEach((i) => {
      const entry = entries[i];
      const contact = entry?.actor.shot.contact ?? null;
      dots.clouds[i].setPoints(entry && crowd ? entry.actor.cloud.filter(({ shotId }) => shotId !== entry.actor.shot.shotId).map(({ at }) => shifted(at, entry.offset)) : []);
      const met = entry?.actor.cloud.find(({ shotId }) => shotId === entry.actor.shot.shotId);
      dots.contacts[i].setPoints(contact && met ? [shifted(met.at, entry.offset)] : []);
    });
    invalidate();
  }, [dots, entries, crowd, invalidate]);
  useLayoutEffect(() => {
    for (const part of lines?.parts ?? []) part.setResolution(size.width, size.height);
    for (const part of [...dots.clouds, ...dots.contacts]) part.setPixelRatio(viewport.dpr);
    invalidate();
  }, [lines, dots, size, viewport.dpr, invalidate]);

  useEffect(() => clock.subscribe(() => invalidate()), [clock, invalidate]);
  useEffect(() => {
    invalidate();
    return () => {
      for (const key of ["a", "b"]) for (const label of [`player:form-${key}`, `measure:${key}`]) board.place(label, null);
      board.place("net", null);
    };
  }, [entries, board, invalidate]);

  useFrame((_, delta) => {
    if (clock.advance(Math.min(delta, 0.1))) invalidate();
    const near = Math.abs(clock.time) <= AT_CONTACT_SEC;
    entries.forEach(({ actor, clip, frame, offset }, i) => {
      const { figure, trail, steps, pose, group, ball: ballRef } = shown[i];
      const tag = `player:form-${actor.key}`;
      if (clip === null || frame === null || steps === null || !group.current) {
        figure.setPose(null);
        trail.update([]);
        if (ballRef.current) ballRef.current.visible = false;
        board.place(tag, null);
        return;
      }
      const position = clip.contact + clock.time * clip.fps;
      const inside = position >= 0 && position <= clip.frames - 1;
      const placed = inside && samplePose(clip.motion, position, pose);
      figure.setPose(placed ? pose : null);
      const origin = originAt(frame, position);
      group.current.matrix.makeTranslation(offset[0], offset[1], 0).multiply(new THREE.Matrix4().makeScale(actor.mirrored ? -1 : 1, 1, 1))
        .multiply(new THREE.Matrix4().makeRotationZ(frame.forward === 1 ? 0 : Math.PI)).multiply(new THREE.Matrix4().makeTranslation(-origin[0], -origin[1], 0));
      group.current.matrixWorldNeedsUpdate = true;
      if (placed) {
        const joints = jointPositions(asset.rig, clip.bones, pose.root, pose.joints);
        const head = toHitter(frame.forward, actor.mirrored, origin, joints, JOINT.head * 3);
        board.place(tag, shifted([head[0], head[1], head[2] + 0.2], offset));
      } else board.place(tag, null);

      const spot = new Float32Array(3);
      const seen = inside && sampleBall(clip, steps, position, spot);
      if (ballRef.current) {
        // At the contact the measured point stands for the ball.
        ballRef.current.visible = seen && !(near && actor.shot.contact !== null);
        if (seen) ballRef.current.position.set(...shifted(toHitter(frame.forward, actor.mirrored, origin, spot), offset));
      }
      const path: Vec3[] = [];
      const met = near ? actor.cloud.find(({ shotId }) => shotId === actor.shot.shotId) : undefined;
      // At the contact the incoming ball ends at the measured point.
      const now = met ? Math.ceil(clip.contact - 0.75) : Math.floor(position);
      for (let f = now; inside && f >= 0 && f > now - TRAIL_SEC * clip.fps; f--) {
        if (!clip.ballValid[f] || (f < now && !steps[f])) break;
        path.unshift(shifted(toHitter(frame.forward, actor.mirrored, originAt(frame, f), clip.ball, f * 3), offset));
      }
      if (path.length > 0 && met) path.push(shifted(met.at, offset));
      else if (path.length > 0 && seen) path.push(shifted(toHitter(frame.forward, actor.mirrored, origin, spot), offset));
      trail.update(calm(path));
    });
    if (entries.length < 2) second.figure.setPose(null);
    lines?.parts[0].setOpacity(near ? 0.25 : 0);
    lines?.parts[1].setOpacity(near ? 1 : 0.14);
    marks.forEach(({ label }, i) => {
      const { actor, offset } = entries[i];
      board.place(`measure:${actor.key}`, near && label ? shifted(label.at, offset) : null);
    });
    board.place("net", [0, 1.62, 0.01]);
  }, -3);

  // A ball mark of the clouds can be chosen: its shot then stands on the stage.
  const toScreen = useRef(new THREE.Matrix4());
  useEffect(() => {
    const element = gl.domElement;
    const targets = (crowd ? entries : []).flatMap(({ actor, offset }) => actor.cloud.map(({ shotId, at }) => ({ id: shotId, key: actor.key, points: [shifted(at, offset), shifted(at, offset)], color: "" })));
    const find = (event: PointerEvent) => {
      toScreen.current.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse).multiply(new THREE.Matrix4().makeRotationX(-Math.PI / 2));
      const index = nearestRibbon(targets, toScreen.current, size, { x: event.offsetX, y: event.offsetY }, coarse ? 22 : 11);
      return index < 0 ? null : targets[index];
    };
    let down: { x: number; y: number } | null = null;
    const onDown = (event: PointerEvent) => { down = { x: event.clientX, y: event.clientY }; };
    const onUp = (event: PointerEvent) => {
      const still = down !== null && Math.hypot(event.clientX - down.x, event.clientY - down.y) < 6;
      down = null;
      const target = still ? find(event) : null;
      if (target) onPick(target.key, target.id);
    };
    const onMove = (event: PointerEvent) => {
      if (event.pointerType === "mouse" && event.buttons === 0) element.style.cursor = find(event) ? "pointer" : "";
    };
    element.addEventListener("pointerdown", onDown);
    element.addEventListener("pointerup", onUp);
    element.addEventListener("pointermove", onMove);
    return () => {
      element.removeEventListener("pointerdown", onDown);
      element.removeEventListener("pointerup", onUp);
      element.removeEventListener("pointermove", onMove);
      element.style.cursor = "";
    };
  }, [gl, camera, size, entries, crowd, coarse, onPick]);

  return (
    <group name="form">
      {shown.map(({ figure, trail, group, ball: ballRef, color }, i) => (
        <group key={i}>
          <group ref={group} matrixAutoUpdate={false}><primitive object={figure.object} /></group>
          <mesh ref={ballRef} geometry={ball} visible={false} renderOrder={7}><meshBasicMaterial color={color} /></mesh>
          <primitive object={trail.ribbons.mesh} />
        </group>
      ))}
      {lines?.parts.map(({ mesh }, i) => <primitive key={i} object={mesh} />)}
      {[...dots.clouds, ...dots.contacts].map(({ points }, i) => <primitive key={i} object={points} />)}
    </group>
  );
}
