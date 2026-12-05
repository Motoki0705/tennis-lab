"use client";

import { type ThreeEvent, useThree } from "@react-three/fiber";
import { useEffect, useLayoutEffect, useMemo, useRef } from "react";
import * as THREE from "three";

import type { SideId } from "@/lib/contract/types";
import { STAGE_EXTENT } from "@/lib/viz3d/coords";
import { DENSITY_RAMP, SIDE_COLOR, STAGE } from "@/lib/viz3d/palette";
import type { DensityGrid, PositionSample } from "@/lib/viz3d/positions";

import { type InstanceSpec, writeInstances } from "./instances";

const DIM = 0.8;
const dot = new THREE.CircleGeometry(0.17, 20);
const hollow = new THREE.RingGeometry(0.11, 0.17, 24);

/**
 * Positions as discs on the ground (filled = observed, ring = estimated),
 * coloured by pair.
 */
export function PositionPoints({
  samples,
  selectedId,
  onSelect,
  onHover,
}: {
  samples: readonly PositionSample[];
  selectedId: string | null;
  onSelect?: (id: string | null) => void;
  onHover?: (id: string | null) => void;
}) {
  const invalidate = useThree((s) => s.invalidate);
  const filledRef = useRef<THREE.InstancedMesh>(null);
  const ringRef = useRef<THREE.InstancedMesh>(null);
  const groups = useMemo(
    () => ({
      observed: samples.filter((s) => s.quality === "observed"),
      estimated: samples.filter((s) => s.quality === "estimated"),
    }),
    [samples],
  );

  const specs = useMemo(() => {
    const court = new THREE.Color(STAGE.court);
    const colors: Record<SideId, THREE.Color> = { A: new THREE.Color(SIDE_COLOR.A), B: new THREE.Color(SIDE_COLOR.B) };
    const build = (list: readonly PositionSample[], z: number): InstanceSpec[] =>
      list.map((s) => {
        const focused = s.id === selectedId;
        const color = colors[s.side].clone();
        if (selectedId !== null && !focused) color.lerp(court, DIM * 0.7);
        return { position: [s.x, s.y, z + (focused ? 0.004 : 0)], color, scale: focused ? 1.6 : 1 };
      });
    return { observed: build(groups.observed, 0.02), estimated: build(groups.estimated, 0.021) };
  }, [groups, selectedId]);

  useLayoutEffect(() => {
    writeInstances(filledRef.current, specs.observed);
    writeInstances(ringRef.current, specs.estimated);
    invalidate();
  }, [specs, invalidate]);

  const handlers = (list: readonly PositionSample[]) => ({
    onClick: (e: ThreeEvent<MouseEvent>) => {
      if (!onSelect || e.instanceId === undefined) return;
      e.stopPropagation();
      onSelect(list[e.instanceId].id);
    },
    onPointerMove: (e: ThreeEvent<PointerEvent>) => {
      if (!onHover || e.instanceId === undefined) return;
      e.stopPropagation();
      onHover(list[e.instanceId].id);
    },
    onPointerOut: () => onHover?.(null),
  });

  return (
    <group name="positions">
      <instancedMesh ref={filledRef} args={[dot, undefined, Math.max(1, groups.observed.length)]} renderOrder={6} {...handlers(groups.observed)}>
        <meshBasicMaterial transparent opacity={0.92} depthWrite={false} />
      </instancedMesh>
      <instancedMesh ref={ringRef} args={[hollow, undefined, Math.max(1, groups.estimated.length)]} renderOrder={6} {...handlers(groups.estimated)}>
        <meshBasicMaterial transparent opacity={0.95} depthWrite={false} side={THREE.DoubleSide} />
      </instancedMesh>
    </group>
  );
}

function rampColor(ramp: readonly string[], v: number): THREE.Color {
  const x = Math.min(1, Math.max(0, v)) * (ramp.length - 1);
  const i = Math.min(ramp.length - 2, Math.floor(x));
  return new THREE.Color(ramp[i]).lerp(new THREE.Color(ramp[i + 1]), x - i);
}

/**
 * Density as a translucent texture over the court. `scaleMax` is shared by
 * the panels being compared so that equal colours mean equal density.
 */
export function DensitySurface({ grid, side, scaleMax }: { grid: DensityGrid; side: SideId; scaleMax: number }) {
  const texture = useMemo(() => {
    const data = new Uint8Array(grid.cols * grid.rows * 4);
    const ramp = DENSITY_RAMP[side];
    for (let i = 0; i < grid.values.length; i++) {
      const v = scaleMax > 0 ? grid.values[i] / scaleMax : 0;
      if (v < 0.02) continue;
      // Texture colours are sRGB bytes, so take the hex values as they are.
      const c = rampColor(ramp, v ** 0.8).convertLinearToSRGB();
      data[i * 4] = Math.round(c.r * 255);
      data[i * 4 + 1] = Math.round(c.g * 255);
      data[i * 4 + 2] = Math.round(c.b * 255);
      data[i * 4 + 3] = Math.round(Math.min(1, 0.15 + 0.85 * v ** 0.7) * 235);
    }
    const t = new THREE.DataTexture(data, grid.cols, grid.rows, THREE.RGBAFormat);
    t.colorSpace = THREE.SRGBColorSpace;
    t.magFilter = THREE.LinearFilter;
    t.minFilter = THREE.LinearFilter;
    t.needsUpdate = true;
    return t;
  }, [grid, side, scaleMax]);
  useEffect(() => () => texture.dispose(), [texture]);
  const width = grid.cols * grid.cellM;
  const height = grid.rows * grid.cellM;
  return (
    <mesh position={[-STAGE_EXTENT.halfWidth + width / 2, -STAGE_EXTENT.halfLength + height / 2, 0.008]} renderOrder={2}>
      <planeGeometry args={[width, height]} />
      <meshBasicMaterial map={texture} transparent depthWrite={false} />
    </mesh>
  );
}
