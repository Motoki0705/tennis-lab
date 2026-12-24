"use client";

import { useFrame, useThree } from "@react-three/fiber";
import { useEffect, useLayoutEffect, useMemo, useRef } from "react";
import * as THREE from "three";

import type { LandingCall } from "@/lib/contract/types";
import { flightCurve } from "@/lib/stage/flight";
import { OUTCOME_COLOR, STAGE } from "@/lib/stage/palette";
import type { FloorZone, SceneShot, SceneTone } from "@/lib/stage/scene";

import type { LabelBoard } from "../labels";
import { nearestRibbon, type Ribbon, ribbonGeometry, Ribbons } from "./ribbons";

const REVEAL_SEC = 1.1;
/** How near a finger or a mouse must come to a line, in pixels. */
const REACH = { coarse: 26, fine: 12 };

/** Landing marks lie on the court: a disc is in, a cross is out, a ring has no call. */
const MARK: Record<LandingCall, THREE.BufferGeometry> = {
  in: new THREE.CircleGeometry(0.17, 28),
  out: crossGeometry(0.24, 0.085),
  unknown: new THREE.RingGeometry(0.1, 0.17, 28),
};
const contactBall = new THREE.SphereGeometry(0.085, 18, 12);

function crossGeometry(reach: number, width: number): THREE.BufferGeometry {
  const bar = (angle: number) => new THREE.PlaneGeometry(2 * reach, width).rotateZ(angle);
  const [a, b] = [bar(Math.PI / 4), bar(-Math.PI / 4)];
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.Float32BufferAttribute([...a.getAttribute("position").array, ...b.getAttribute("position").array], 3));
  geometry.setIndex([...a.getIndex()!.array, ...[...b.getIndex()!.array].map((i) => i + 4)]);
  return geometry;
}

interface Mark {
  shot: number;
  at: THREE.Vector3;
}

/** Marks of one shape, one instance per shot; the marks of the shots out of focus fade. */
function Marks({ marks, geometry, colors, focus, lit = false }: {
  marks: readonly Mark[];
  geometry: THREE.BufferGeometry;
  /** By shot. */
  colors: readonly THREE.Color[];
  focus: number;
  lit?: boolean;
}) {
  const mesh = useRef<THREE.InstancedMesh>(null);
  const invalidate = useThree((state) => state.invalidate);
  useLayoutEffect(() => {
    const target = mesh.current;
    if (!target) return;
    const matrix = new THREE.Matrix4();
    const faded = new THREE.Color(STAGE.court).multiplyScalar(0.8);
    marks.forEach(({ shot, at }, i) => {
      const focused = shot === focus;
      const size = focused ? 1.5 : 1;
      target.setMatrixAt(i, matrix.makeScale(size, size, size).setPosition(at));
      target.setColorAt(i, focus < 0 || focused ? colors[shot] : colors[shot].clone().lerp(faded, 0.82));
    });
    target.count = marks.length;
    target.instanceMatrix.needsUpdate = true;
    if (target.instanceColor) target.instanceColor.needsUpdate = true;
    invalidate();
  }, [marks, colors, focus, invalidate]);
  if (marks.length === 0) return null;
  return (
    <instancedMesh key={marks.length} ref={mesh} args={[geometry, undefined, marks.length]} renderOrder={lit ? 0 : 2} frustumCulled={false} castShadow={lit}>
      {lit ? <meshLambertMaterial emissive="#ffffff" emissiveIntensity={0.05} /> : <meshBasicMaterial transparent opacity={0.95} depthWrite={false} side={THREE.DoubleSide} />}
    </instancedMesh>
  );
}

function outline({ minX, maxX, minY, maxY }: FloorZone["rect"]): THREE.BufferGeometry {
  return new THREE.BufferGeometry().setFromPoints([[minX, minY], [maxX, minY], [maxX, maxY], [minX, maxY]].map(([x, y]) => new THREE.Vector3(x, y, 0.01)));
}

function Zone({ zone }: { zone: FloorZone }) {
  const { minX, maxX, minY, maxY } = zone.rect;
  const edge = useMemo(() => outline(zone.rect), [zone.rect]);
  useEffect(() => () => edge.dispose(), [edge]);
  return (
    <group>
      <mesh position={[(minX + maxX) / 2, (minY + maxY) / 2, 0.006]} renderOrder={0}>
        <planeGeometry args={[maxX - minX, maxY - minY]} />
        <meshBasicMaterial color={zone.color} transparent opacity={0.08 + 0.42 * zone.strength} depthWrite={false} />
      </mesh>
      <lineLoop geometry={edge} renderOrder={1}>
        <lineBasicMaterial color={zone.color} transparent opacity={zone.marked ? 0.95 : 0.4} depthWrite={false} />
      </lineLoop>
    </group>
  );
}

/**
 * Many shots at once: their paths, their marks and the zones of the floor. The
 * focused shot stays bright and the others step back.
 */
export function ShotsLayer({ shots, tones, zones, marks, focusId, animate, coarse, pickable, onHover, onPick, board }: {
  shots: readonly SceneShot[];
  tones: readonly SceneTone[];
  zones: readonly FloorZone[];
  marks: "landing" | "contact";
  focusId: string | null;
  /** Draw the paths from the racket outwards once, when the shots change. */
  animate: boolean;
  coarse: boolean;
  pickable: boolean;
  onHover: (shotId: string | null) => void;
  onPick: (shotId: string | null) => void;
  board: LabelBoard;
}) {
  const { gl, camera, size, invalidate } = useThree();
  const colors = useMemo(() => {
    const byTone = new Map(tones.map(({ id, color }) => [id, color]));
    return shots.map(({ tone }) => new THREE.Color(byTone.get(tone) ?? OUTCOME_COLOR.unknown));
  }, [shots, tones]);
  const quiet = useMemo(() => new Set(tones.filter((tone) => tone.quiet).map(({ id }) => id)), [tones]);
  const focus = focusId === null ? -1 : shots.findIndex(({ shotId }) => shotId === focusId);

  const lines = useMemo(() => {
    // A shot whose flight has a gap is several lines; focus and picking go by shot.
    const ribbons = shots.flatMap(({ shotId, flight, tone }, shot): (Ribbon & { shot: number })[] => (flight?.runs ?? []).filter((run) => run.length > 1)
      .map((run) => ({ id: shotId, shot, points: flightCurve(run), color: `#${colors[shot].getHexString()}`, strength: quiet.has(tone) ? 0.3 : 1 })));
    if (ribbons.length === 0) return null;
    const dense = shots.length > 60 ? 0.7 : shots.length > 25 ? 0.85 : 1;
    const geometry = ribbonGeometry(ribbons);
    // The shader compares the focus with the shot, not with the line.
    const place = geometry.getAttribute("place") as THREE.BufferAttribute;
    let vertex = 0;
    for (const { points, shot } of ribbons) for (let i = 0; i < points.length * 2; i++) place.setZ(vertex++, shot);
    return {
      ribbons, geometry,
      paths: new Ribbons(geometry, { width: shots.length > 60 ? 2.6 : 3.4, opacity: dense, tail: 0.75 }),
      glow: new Ribbons(geometry, { width: 13, opacity: 0.2 * dense, tail: 1, glow: true }),
      shadows: new Ribbons(geometry, { width: 3, opacity: 0.3 * dense, tail: 0.6, shadow: true }),
    };
  }, [shots, colors, quiet]);
  useEffect(() => () => {
    lines?.geometry.dispose();
    lines?.paths.dispose();
    lines?.glow.dispose();
    lines?.shadows.dispose();
  }, [lines]);
  useLayoutEffect(() => {
    for (const part of lines ? [lines.paths, lines.glow, lines.shadows] : []) {
      part.setResolution(size.width, size.height);
      part.setFocus(focus);
    }
    invalidate();
  }, [lines, size, focus, invalidate]);

  const reveal = useRef(1);
  useLayoutEffect(() => {
    reveal.current = animate ? 0 : 1;
    invalidate();
  }, [lines, animate, invalidate]);
  useFrame((_, delta) => {
    if (!lines) return;
    if (reveal.current < 1) {
      reveal.current = Math.min(1, reveal.current + Math.min(delta, 0.05) / REVEAL_SEC);
      invalidate();
    }
    const share = 1 - (1 - reveal.current) ** 2;
    for (const part of [lines.paths, lines.glow, lines.shadows]) part.setReveal(share);
  }, -2);

  const landed = useMemo(() => (["in", "out", "unknown"] as const).map((call) => ({
    call,
    marks: marks === "contact" ? [] : shots.flatMap(({ landing }, shot): Mark[] => (landing?.call === call ? [{ shot, at: new THREE.Vector3(landing.x, landing.y, 0.018) }] : [])),
  })), [shots, marks]);
  const met = useMemo(() => shots.flatMap(({ contact }, shot): Mark[] => (contact && (marks === "contact" || shot === focus) ? [{ shot, at: new THREE.Vector3(...contact) }] : [])), [shots, marks, focus]);
  const stems = useMemo(() => {
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute("position", new THREE.Float32BufferAttribute(met.flatMap(({ at }) => [at.x, at.y, 0.01, at.x, at.y, at.z]), 3));
    geometry.setAttribute("color", new THREE.Float32BufferAttribute(met.flatMap(({ shot }) => [0.1, 1].flatMap((light) => colors[shot].clone().multiplyScalar(focus >= 0 && shot !== focus ? light * 0.25 : light).toArray())), 3));
    return geometry;
  }, [met, colors, focus]);
  useEffect(() => () => stems.dispose(), [stems]);

  // Labels: the number of each zone on the ground, and the callout above the focused shot.
  useLayoutEffect(() => {
    for (const { id, label } of zones) board.place(`zone:${id}`, [label.at[0], label.at[1], 0.02]);
    invalidate();
    return () => {
      for (const { id } of zones) board.place(`zone:${id}`, null);
    };
  }, [zones, board, invalidate]);
  useLayoutEffect(() => {
    const shot = focus < 0 ? null : shots[focus];
    const path = shot?.flight?.runs.flat() ?? [];
    const top = path.reduce<(typeof path)[number] | null>((best, point) => (best === null || point[3] > best[3] ? point : best), null);
    const at = top ? ([top[1], top[2], top[3] + 0.15] as const) : shot?.contact ? ([shot.contact[0], shot.contact[1], shot.contact[2] + 0.2] as const)
      : shot?.landing ? ([shot.landing.x, shot.landing.y, 0.3] as const) : null;
    board.place("callout", at);
    invalidate();
    return () => board.place("callout", null);
  }, [shots, focus, board, invalidate]);

  // Picking: the nearest path on the screen, else the nearest mark.
  const toScreen = useRef(new THREE.Matrix4());
  useEffect(() => {
    if (!pickable) return;
    const element = gl.domElement;
    const marked: (Ribbon & { shot: number })[] = shots.flatMap(({ shotId, landing, contact }, shot) => {
      const at = marks === "contact" ? contact : landing ? ([landing.x, landing.y, 0] as const) : null;
      return at ? [{ id: shotId, shot, points: [at, at], color: "" }] : [];
    });
    const find = (event: PointerEvent) => {
      const court = new THREE.Matrix4().makeRotationX(-Math.PI / 2);
      toScreen.current.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse).multiply(court);
      const pointer = { x: event.offsetX, y: event.offsetY };
      const reach = coarse ? REACH.coarse : REACH.fine;
      const line = lines ? nearestRibbon(lines.ribbons, toScreen.current, size, pointer, reach) : -1;
      if (line >= 0) return lines!.ribbons[line].id;
      const mark = nearestRibbon(marked, toScreen.current, size, pointer, reach);
      return mark >= 0 ? marked[mark].id : null;
    };
    let down: { x: number; y: number } | null = null;
    const onDown = (event: PointerEvent) => { down = { x: event.clientX, y: event.clientY }; };
    const onUp = (event: PointerEvent) => {
      const still = down !== null && Math.hypot(event.clientX - down.x, event.clientY - down.y) < 6;
      down = null;
      if (still) onPick(find(event));
    };
    const onMove = (event: PointerEvent) => {
      if (event.pointerType !== "mouse" || event.buttons !== 0) return;
      const id = find(event);
      element.style.cursor = id === null ? "" : "pointer";
      onHover(id);
    };
    const onLeave = () => {
      element.style.cursor = "";
      onHover(null);
    };
    element.addEventListener("pointerdown", onDown);
    element.addEventListener("pointerup", onUp);
    element.addEventListener("pointermove", onMove);
    element.addEventListener("pointerleave", onLeave);
    return () => {
      element.removeEventListener("pointerdown", onDown);
      element.removeEventListener("pointerup", onUp);
      element.removeEventListener("pointermove", onMove);
      element.removeEventListener("pointerleave", onLeave);
      element.style.cursor = "";
    };
  }, [pickable, gl, camera, size, lines, shots, marks, coarse, onHover, onPick]);

  return (
    <group name="shots">
      {zones.map((zone) => <Zone key={zone.id} zone={zone} />)}
      {lines && <primitive object={lines.shadows.mesh} />}
      {lines && <primitive object={lines.glow.mesh} />}
      {lines && <primitive object={lines.paths.mesh} />}
      {landed.map(({ call, marks: list }) => <Marks key={call} marks={list} geometry={MARK[call]} colors={colors} focus={focus} />)}
      <Marks marks={met} geometry={contactBall} colors={colors} focus={focus} lit />
      <lineSegments geometry={stems} renderOrder={1}><lineBasicMaterial vertexColors transparent opacity={0.8} depthWrite={false} /></lineSegments>
    </group>
  );
}
