"use client";

import { type ThreeEvent, useThree } from "@react-three/fiber";
import { useEffect, useLayoutEffect, useMemo, useRef } from "react";
import * as THREE from "three";
import { Line2 } from "three/examples/jsm/lines/Line2.js";
import { LineGeometry } from "three/examples/jsm/lines/LineGeometry.js";
import { LineMaterial } from "three/examples/jsm/lines/LineMaterial.js";
import { LineSegments2 } from "three/examples/jsm/lines/LineSegments2.js";
import { LineSegmentsGeometry } from "three/examples/jsm/lines/LineSegmentsGeometry.js";

import { NEUTRAL, OUT_MARK, STAGE } from "@/lib/viz3d/palette";
import { smoothSegment, subdivisionsFor, type TrajectoryCategory, type TrajectoryItem } from "@/lib/viz3d/trajectories";

import { type InstanceSpec, writeInstances } from "./instances";

/** How far an unfocused trajectory fades towards the court while another is focused. */
const DIM = 0.86;

interface Batch {
  geometry: LineSegmentsGeometry;
  material: LineMaterial;
  object: LineSegments2;
  /** Item index for each line segment. */
  owner: Int32Array;
  /** Base colour per segment end (linear RGB, two ends per segment). */
  base: Float32Array;
}

function buildBatch(
  items: readonly TrajectoryItem[],
  indices: number[],
  colorOf: (item: TrajectoryItem) => THREE.Color,
  dashed: boolean,
  look: { subdivisions: number; width: number; opacity: number },
): Batch | null {
  const { subdivisions, width, opacity } = look;
  const positions: number[] = [];
  const colors: number[] = [];
  const owner: number[] = [];
  for (const index of indices) {
    const item = items[index];
    const c = colorOf(item);
    for (const segment of item.segments) {
      const points = smoothSegment(segment, subdivisions);
      for (let k = 0; k < points.length - 1; k++) {
        positions.push(...points[k], ...points[k + 1]);
        colors.push(c.r, c.g, c.b, c.r, c.g, c.b);
        owner.push(index);
      }
    }
  }
  if (owner.length === 0) return null;
  const geometry = new LineSegmentsGeometry();
  geometry.setPositions(positions);
  geometry.setColors(colors);
  const material = new LineMaterial({
    vertexColors: true,
    linewidth: width,
    transparent: true,
    opacity,
    dashed,
    dashSize: 0.32,
    gapSize: 0.26,
    depthWrite: false,
  });
  const object = new LineSegments2(geometry, material);
  if (dashed) object.computeLineDistances();
  return { geometry, material, object, owner: Int32Array.from(owner), base: Float32Array.from(colors) };
}

export interface TrajectoryLayerProps {
  /** Items to draw; run `prepareTrajectories` first so nothing is dropped silently. */
  items: readonly TrajectoryItem[];
  categories: readonly TrajectoryCategory[];
  selectedId: string | null;
  hoveredId: string | null;
  onHover?: (id: string | null) => void;
  onSelect?: (id: string | null) => void;
}

/**
 * Many trajectories in two draw calls (solid and dashed groups), with the
 * selected or hovered one drawn on top with a halo, its ground shadow and drop
 * lines. Bounce marks follow the 2D map: filled = observed, ring = estimated,
 * cross = out.
 */
export function TrajectoryLayer({ items, categories, selectedId, hoveredId, onHover, onSelect }: TrajectoryLayerProps) {
  const invalidate = useThree((s) => s.invalidate);
  const colorOf = useMemo(() => {
    const byId = new Map(categories.map((c) => [c.id, new THREE.Color(c.color)]));
    return (item: TrajectoryItem) => byId.get(item.category) ?? new THREE.Color(NEUTRAL);
  }, [categories]);
  const dashedIds = useMemo(() => new Set(categories.filter((c) => c.dashed).map((c) => c.id)), [categories]);

  const batches = useMemo(() => {
    const solid: number[] = [];
    const dashed: number[] = [];
    items.forEach((item, i) => (dashedIds.has(item.category) ? dashed : solid).push(i));
    // Dense sets get thinner, lighter lines so the crossing pattern stays readable.
    const look =
      items.length > 150
        ? { subdivisions: 3, width: 1.2, opacity: 0.6 }
        : items.length > 50
          ? { subdivisions: 5, width: 1.5, opacity: 0.75 }
          : { subdivisions: 6, width: 2, opacity: 0.92 };
    look.subdivisions = subdivisionsFor(items, look.subdivisions);
    return [buildBatch(items, solid, colorOf, false, look), buildBatch(items, dashed, colorOf, true, look)].filter(
      (b): b is Batch => b !== null,
    );
  }, [items, colorOf, dashedIds]);
  useEffect(() => () => batches.forEach((b) => (b.geometry.dispose(), b.material.dispose())), [batches]);

  const focusId = selectedId ?? hoveredId;
  const focusIndex = focusId === null ? -1 : items.findIndex((item) => item.id === focusId);

  // Fade the others while one trajectory is focused.
  useLayoutEffect(() => {
    const court = new THREE.Color(STAGE.court);
    for (const batch of batches) {
      const colors = Float32Array.from(batch.base);
      if (focusIndex >= 0) {
        for (let s = 0; s < batch.owner.length; s++) {
          if (batch.owner[s] === focusIndex) continue;
          for (let k = s * 6; k < s * 6 + 6; k += 3) {
            colors[k] += (court.r - colors[k]) * DIM;
            colors[k + 1] += (court.g - colors[k + 1]) * DIM;
            colors[k + 2] += (court.b - colors[k + 2]) * DIM;
          }
        }
      }
      batch.geometry.setColors(colors);
    }
    invalidate();
  }, [batches, focusIndex, invalidate]);

  const pick = (e: ThreeEvent<PointerEvent | MouseEvent>, batch: Batch) => {
    const index = e.faceIndex ?? -1;
    return index >= 0 && index < batch.owner.length ? items[batch.owner[index]].id : null;
  };

  return (
    <group name="trajectories">
      {batches.map((batch, i) => (
        <primitive
          key={i}
          object={batch.object}
          onPointerMove={(e: ThreeEvent<PointerEvent>) => {
            if (!onHover) return;
            e.stopPropagation();
            onHover(pick(e, batch));
          }}
          onPointerOut={() => onHover?.(null)}
          onClick={(e: ThreeEvent<MouseEvent>) => {
            if (!onSelect) return;
            e.stopPropagation();
            onSelect(pick(e, batch));
          }}
        />
      ))}
      <EndMarks items={items} colorOf={colorOf} focusIndex={focusIndex} onSelect={onSelect} onHover={onHover} />
      {focusIndex >= 0 && <Highlight item={items[focusIndex]} color={colorOf(items[focusIndex])} />}
    </group>
  );
}

function fatLine(points: readonly (readonly [number, number, number])[], color: THREE.Color | string, width: number, opacity: number) {
  const geometry = new LineGeometry();
  geometry.setPositions(points.flatMap((p) => [p[0], p[1], p[2]]));
    // All transparent so renderOrder decides the stacking (halo under line); opaque lines would draw first.
  const material = new LineMaterial({ color: new THREE.Color(color).getHex(), linewidth: width, transparent: true, opacity, depthWrite: false });
  return new Line2(geometry, material);
}

/** The focused trajectory: halo, line, ground shadow and drop lines at both ends. */
function Highlight({ item, color }: { item: TrajectoryItem; color: THREE.Color }) {
  const group = useMemo(() => {
    const g = new THREE.Group();
    g.name = "highlight";
    for (const segment of item.segments) {
      const points = smoothSegment(segment, 8);
      const shadow = fatLine(points.map((p) => [p[0], p[1], 0.006] as const), "#000000", 3, 0.42);
      const halo = fatLine(points, STAGE.backgroundBottom, 8, 0.6);
      const line = fatLine(points, color, 4, 1);
      shadow.renderOrder = 1;
      halo.renderOrder = 2;
      line.renderOrder = 3;
      g.add(shadow, halo, line);
    }
    const first = item.segments[0][0];
    const lastSegment = item.segments[item.segments.length - 1];
    const last = lastSegment[lastSegment.length - 1];
    for (const s of [first, last]) {
      if (s[3] < 0.05) continue;
      const drop = fatLine([[s[1], s[2], 0], [s[1], s[2], s[3]]], STAGE.line, 1.2, 0.55);
      drop.renderOrder = 1;
      g.add(drop);
    }
    return g;
  }, [item, color]);
  useEffect(
    () => () =>
      group.traverse((o) => {
        if (o instanceof Line2) {
          o.geometry.dispose();
          (o.material as LineMaterial).dispose();
        }
      }),
    [group],
  );
  return <primitive object={group} />;
}

const disc = new THREE.CircleGeometry(0.13, 24);
const ring = new THREE.RingGeometry(0.085, 0.14, 28);
const backing = new THREE.CircleGeometry(0.2, 24);
const cross = (() => {
  const a = new THREE.PlaneGeometry(0.36, 0.075);
  a.rotateZ(Math.PI / 4);
  const b = new THREE.PlaneGeometry(0.36, 0.075);
  b.rotateZ(-Math.PI / 4);
  const merged = new THREE.BufferGeometry();
  const pos = [...a.getAttribute("position").array, ...b.getAttribute("position").array];
  const idx = [...(a.index?.array ?? []), ...(b.index?.array ?? []).map((i) => i + 4)];
  merged.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3));
  merged.setIndex(idx);
  return merged;
})();
const contactDot = new THREE.SphereGeometry(0.055, 12, 8);

type MarkKind = "filled" | "ring" | "out" | "contact";
type Mark = { item: number; position: readonly [number, number, number] };

/** Bounce marks and contact dots as instanced meshes (one draw call per kind). */
function EndMarks({
  items,
  colorOf,
  focusIndex,
  onSelect,
  onHover,
}: {
  items: readonly TrajectoryItem[];
  colorOf: (item: TrajectoryItem) => THREE.Color;
  focusIndex: number;
  onSelect?: (id: string | null) => void;
  onHover?: (id: string | null) => void;
}) {
  const invalidate = useThree((s) => s.invalidate);
  const marks = useMemo(() => {
    const out: Record<MarkKind, Mark[]> = { filled: [], ring: [], out: [], contact: [] };
    items.forEach((item, i) => {
      const s = item.segments[0][0];
      out.contact.push({ item: i, position: [s[1], s[2], s[3]] });
      const b = item.bounce;
      if (!b) return;
      const kind: MarkKind = b.call === "out" ? "out" : b.source === "observed" && b.call === "in" ? "filled" : "ring";
      out[kind].push({ item: i, position: [b.x, b.y, 0.012] });
    });
    return out;
  }, [items]);

  const specs = useMemo(() => {
    const court = new THREE.Color(STAGE.court);
    const unknown = new THREE.Color(NEUTRAL);
    const out = new THREE.Color(OUT_MARK);
    const white = new THREE.Color("#ffffff");
    const build = (list: Mark[], colorFor: (item: TrajectoryItem) => THREE.Color, lift = 0): InstanceSpec[] =>
      list.map((mark) => {
        const color = colorFor(items[mark.item]).clone();
        if (focusIndex >= 0 && mark.item !== focusIndex) color.lerp(court, DIM);
        return { position: [mark.position[0], mark.position[1], mark.position[2] + lift], color };
      });
    return {
      filled: build(marks.filled, colorOf),
      ring: build(marks.ring, (item) => (item.bounce?.call === "unknown" ? unknown : colorOf(item))),
      out: build(marks.out, () => out),
      backing: build(marks.out, () => white, -0.002),
      contact: build(marks.contact, colorOf),
    };
  }, [marks, items, colorOf, focusIndex]);

  const filledRef = useRef<THREE.InstancedMesh>(null);
  const ringRef = useRef<THREE.InstancedMesh>(null);
  const outRef = useRef<THREE.InstancedMesh>(null);
  const backingRef = useRef<THREE.InstancedMesh>(null);
  const contactRef = useRef<THREE.InstancedMesh>(null);
  useLayoutEffect(() => {
    writeInstances(filledRef.current, specs.filled);
    writeInstances(ringRef.current, specs.ring);
    writeInstances(outRef.current, specs.out);
    writeInstances(backingRef.current, specs.backing);
    writeInstances(contactRef.current, specs.contact);
    invalidate();
  }, [specs, invalidate]);

  const handlers = (list: Mark[]) => ({
    onClick: (e: ThreeEvent<MouseEvent>) => {
      if (!onSelect || e.instanceId === undefined) return;
      e.stopPropagation();
      onSelect(items[list[e.instanceId].item].id);
    },
    onPointerMove: (e: ThreeEvent<PointerEvent>) => {
      if (!onHover || e.instanceId === undefined) return;
      e.stopPropagation();
      onHover(items[list[e.instanceId].item].id);
    },
    onPointerOut: () => onHover?.(null),
  });

  const capacity = Math.max(1, items.length);
  return (
    <group name="marks">
      <instancedMesh ref={backingRef} args={[backing, undefined, capacity]} renderOrder={4}>
        <meshBasicMaterial transparent opacity={0.75} depthWrite={false} />
      </instancedMesh>
      <instancedMesh ref={filledRef} args={[disc, undefined, capacity]} renderOrder={5} {...handlers(marks.filled)}>
        <meshBasicMaterial depthWrite={false} />
      </instancedMesh>
      <instancedMesh ref={ringRef} args={[ring, undefined, capacity]} renderOrder={5} {...handlers(marks.ring)}>
        <meshBasicMaterial depthWrite={false} side={THREE.DoubleSide} />
      </instancedMesh>
      <instancedMesh ref={outRef} args={[cross, undefined, capacity]} renderOrder={5} {...handlers(marks.out)}>
        <meshBasicMaterial depthWrite={false} side={THREE.DoubleSide} />
      </instancedMesh>
      <instancedMesh ref={contactRef} args={[contactDot, undefined, capacity]} {...handlers(marks.contact)}>
        <meshBasicMaterial />
      </instancedMesh>
    </group>
  );
}
