"use client";

import { useFrame, useThree } from "@react-three/fiber";
import { useEffect, useLayoutEffect, useMemo, useRef } from "react";
import * as THREE from "three";

import type { PlayerCard } from "@/lib/analysis/players";
import { ballSteps, personAt, type PointClip, sampleBall } from "@/lib/motion/clip";
import { emptyPose, JOINT, jointPositions, samplePose } from "@/lib/motion/rig";
import type { Vec3 } from "@/lib/stage/camera";
import { outfitOf } from "@/lib/stage/cast";
import type { PlaybackClock } from "@/lib/stage/clock";
import { STAGE } from "@/lib/stage/palette";

import type { LabelBoard } from "../labels";
import { Figure, type FigureLook } from "./figure";
import type { LiveCast } from "./live-cast";
import { Trail } from "./ribbons";
import type { RigAsset } from "./rig-asset";

const TRAIL_SEC = 0.75;
const PULSE_SEC = 0.4;
const BALL_RADIUS = 0.055;
const ball = new THREE.SphereGeometry(BALL_RADIUS, 24, 16);
const disc = new THREE.CircleGeometry(1, 40);
const ring = new THREE.RingGeometry(0.86, 1, 56);

/** The four players and the ball of one point, at the clock's time. */
export function ReplayLayer({ asset, clip, clock, players, selectedId, hiddenId, contacts, still, live, board }: {
  asset: RigAsset;
  clip: PointClip;
  clock: PlaybackClock;
  players: readonly PlayerCard[];
  selectedId: string | null;
  /** The player whose own view is shown; their figure would block it. */
  hiddenId: string | null;
  /** Contact times of the point's shots, in seconds of the clip. */
  contacts: readonly number[];
  /** One moment among the paths of other shots: the ball leaves no trail. */
  still: boolean;
  live: LiveCast;
  board: LabelBoard;
}) {
  const invalidate = useThree((state) => state.invalidate);
  const size = useThree((state) => state.size);
  const cards = useMemo(() => new Map(players.map((player) => [player.id, player])), [players]);
  const figures = useMemo(() => clip.tracks.map(({ bones }) => {
    const figure = new Figure(asset.rig, asset.geometry);
    if (bones) figure.setBones(bones);
    return { figure, pose: emptyPose() };
  }), [asset, clip]);
  useEffect(() => () => figures.forEach(({ figure }) => figure.dispose()), [figures]);
  // Who stands in which figure changes with the time, so the looks are ready for everyone, and one for nobody known.
  const looks = useMemo(() => {
    const look = (card: PlayerCard | null): FigureLook => ({ outfit: outfitOf(card, card !== null && card.id === selectedId), rim: 0.42, rimColor: "#a5ecdf", ghost: false });
    return { known: new Map([...cards].map(([id, card]) => [id, look(card)])), unknown: look(null) };
  }, [cards, selectedId]);
  useEffect(() => invalidate(), [looks, invalidate]);

  const steps = useMemo(() => ballSteps(clip), [clip]);
  const trail = useMemo(() => new Trail(Math.ceil(TRAIL_SEC * clip.fps) + 2, new THREE.Color(STAGE.ball), { width: 7, opacity: 0.85, tail: 1 }), [clip.fps]);
  useEffect(() => () => trail.dispose(), [trail]);
  useLayoutEffect(() => trail.ribbons.setResolution(size.width, size.height), [trail, size]);

  const ballMesh = useRef<THREE.Group>(null);
  const ballShade = useRef<THREE.Mesh>(null);
  const pulse = useRef<THREE.Mesh<THREE.BufferGeometry, THREE.MeshBasicMaterial>>(null);
  const halo = useRef<THREE.Mesh>(null);

  useEffect(() => clock.subscribe(() => invalidate()), [clock, invalidate]);
  useEffect(() => {
    invalidate();
    return () => {
      live.clear();
      for (const id of cards.keys()) board.place(`player:${id}`, null);
      board.place("ball", null);
    };
  }, [clip, cards, live, board, invalidate]);

  useFrame((_, delta) => {
    if (clock.advance(Math.min(delta, 0.1))) invalidate();
    const position = clock.time * clip.fps;
    const frame = Math.min(clip.frames - 1, Math.max(0, Math.round(position)));
    live.clear();
    clip.tracks.forEach((track, i) => {
      const entry = figures[i];
      const person = personAt(track.people, frame)?.playerId ?? null;
      entry.figure.setLook((person === null ? undefined : looks.known.get(person)) ?? looks.unknown);
      const placed = track.bones !== null && samplePose(track.motion, position, entry.pose);
      entry.figure.setPose(placed && (person === null || person !== hiddenId) ? entry.pose : null);
      if (!placed || track.bones === null || person === null) return;
      const joints = jointPositions(asset.rig, track.bones, entry.pose.root, entry.pose.joints);
      const at = (joint: number): Vec3 => [joints[joint * 3], joints[joint * 3 + 1], joints[joint * 3 + 2]];
      const [hips, head] = [at(JOINT.pelvis), at(JOINT.head)];
      live.players.set(person, { head, ground: [hips[0], hips[1]] });
      board.place(`player:${person}`, person === hiddenId ? null : [head[0], head[1], head[2] + 0.34]);
    });
    for (const id of cards.keys()) if (!live.players.has(id)) board.place(`player:${id}`, null);

    const own = selectedId === null ? undefined : live.players.get(selectedId);
    if (halo.current) {
      halo.current.visible = own !== undefined && selectedId !== hiddenId;
      if (own) halo.current.position.set(own.ground[0], own.ground[1], 0.014);
    }

    const spot = new Float32Array(3);
    const seen = sampleBall(clip, steps, position, spot);
    live.moveBall(seen ? [spot[0], spot[1], spot[2]] : null);
    if (ballMesh.current && ballShade.current) {
      ballMesh.current.visible = ballShade.current.visible = seen;
      ballMesh.current.position.set(spot[0], spot[1], Math.max(spot[2], BALL_RADIUS));
      ballShade.current.position.set(spot[0], spot[1], 0.012);
      // The higher the ball, the wider and fainter its shadow: it shows where the ball is above the court.
      ballShade.current.scale.setScalar(0.09 + 0.045 * Math.max(spot[2], 0));
      (ballShade.current.material as THREE.MeshBasicMaterial).opacity = 0.62 / (1 + 0.55 * Math.max(spot[2], 0));
    }
    const line: Vec3[] = [];
    const now = Math.min(clip.frames - 1, Math.floor(position));
    for (let f = now; !still && f > now - TRAIL_SEC * clip.fps && f >= 0; f--) {
      // The trail ends at a gap and at a jump: the ball was not seen on the way.
      if (!clip.ballValid[f] || (f < now && !steps[f])) break;
      line.unshift([clip.ball[f * 3], clip.ball[f * 3 + 1], clip.ball[f * 3 + 2]]);
    }
    if (seen && line.length > 0) line.push([spot[0], spot[1], spot[2]]);
    trail.update(seen ? line : []);

    if (pulse.current) {
      const hit = contacts.findLast((time) => time <= clock.time + 1e-6);
      const age = hit === undefined ? Infinity : clock.time - hit;
      const at = !still && age < PULSE_SEC && hit !== undefined && sampleBall(clip, steps, hit * clip.fps, spot);
      pulse.current.visible = at !== false && age < PULSE_SEC;
      if (pulse.current.visible) {
        const share = age / PULSE_SEC;
        pulse.current.position.set(spot[0], spot[1], Math.max(0.05, spot[2]));
        pulse.current.scale.setScalar(0.1 + 0.36 * (1 - (1 - share) ** 3));
        pulse.current.material.opacity = 0.9 * (1 - share) ** 1.5;
      }
    }
  }, -3);

  // The pulse is a ring that always faces the camera.
  useFrame(({ camera }) => {
    if (pulse.current?.visible && pulse.current.parent) {
      pulse.current.quaternion.copy(pulse.current.parent.getWorldQuaternion(new THREE.Quaternion()).invert().multiply(camera.quaternion));
    }
  }, -0.5);

  return (
    <group name="replay">
      {figures.map(({ figure }, i) => <primitive key={i} object={figure.object} />)}
      <mesh ref={halo} geometry={ring} scale={0.52} visible={false} renderOrder={1}>
        <meshBasicMaterial color={STAGE.accent} transparent opacity={0.8} depthWrite={false} />
      </mesh>
      <group ref={ballMesh} visible={false}>
        <mesh geometry={ball}><meshBasicMaterial color={STAGE.ball} /></mesh>
        <mesh geometry={ball} scale={1.75}><meshBasicMaterial color={STAGE.ball} transparent opacity={0.2} depthWrite={false} /></mesh>
      </group>
      <mesh ref={ballShade} geometry={disc} visible={false} renderOrder={1}>
        <meshBasicMaterial color="#000000" transparent opacity={0.5} depthWrite={false} />
      </mesh>
      <mesh ref={pulse} geometry={ring} visible={false} renderOrder={5}>
        <meshBasicMaterial color={STAGE.ball} transparent depthWrite={false} depthTest={false} side={THREE.DoubleSide} />
      </mesh>
      <primitive object={trail.ribbons.mesh} />
    </group>
  );
}
