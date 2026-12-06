"use client";

import { type ThreeEvent, useThree } from "@react-three/fiber";
import { useEffect, useLayoutEffect, useMemo, useRef } from "react";
import * as THREE from "three";

import { DENSITY_RAMP, densityStyle, NEUTRAL, SIDE_COLOR, STAGE } from "@/lib/viz3d/palette";
import { DENSITY_FLOOR, type DensityGrid, type PositionSample } from "@/lib/viz3d/positions";
import type { CourtSide } from "@/lib/viz3d/side";

import { type InstanceSpec, writeInstances } from "./instances";

const DIM = 0.8;
const dot = new THREE.CircleGeometry(0.17, 20);
const hollow = new THREE.RingGeometry(0.11, 0.17, 24);
const core = new THREE.CircleGeometry(0.1, 20);

/**
 * Positions as discs on the ground, coloured by pair: filled = observed,
 * ring = estimated, ring with a grey centre = unknown.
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
  const coreRef = useRef<THREE.InstancedMesh>(null);
  const groups = useMemo(() => {
    const unknown = samples.filter((s) => s.quality === "unknown");
    return {
      observed: samples.filter((s) => s.quality === "observed"),
      // Estimated and unknown share the ring; unknown adds the grey centre.
      ringed: [...samples.filter((s) => s.quality === "estimated"), ...unknown],
      unknown,
    };
  }, [samples]);

  const specs = useMemo(() => {
    const court = new THREE.Color(STAGE.court);
    const colors: Record<CourtSide, THREE.Color> = { A: new THREE.Color(SIDE_COLOR.A), B: new THREE.Color(SIDE_COLOR.B) };
    const neutral = new THREE.Color(NEUTRAL);
    const build = (list: readonly PositionSample[], z: number, fill?: THREE.Color): InstanceSpec[] =>
      list.map((s) => {
        const focused = s.id === selectedId;
        const color = (fill ?? colors[s.side]).clone();
        if (selectedId !== null && !focused) color.lerp(court, DIM * 0.7);
        return { position: [s.x, s.y, z + (focused ? 0.004 : 0)], color, scale: focused ? 1.6 : 1 };
      });
    return {
      observed: build(groups.observed, 0.02),
      ringed: build(groups.ringed, 0.021),
      unknown: build(groups.unknown, 0.019, neutral),
    };
  }, [groups, selectedId]);

  useLayoutEffect(() => {
    writeInstances(filledRef.current, specs.observed);
    writeInstances(ringRef.current, specs.ringed);
    writeInstances(coreRef.current, specs.unknown);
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
      <instancedMesh ref={ringRef} args={[hollow, undefined, Math.max(1, groups.ringed.length)]} renderOrder={6} {...handlers(groups.ringed)}>
        <meshBasicMaterial transparent opacity={0.95} depthWrite={false} side={THREE.DoubleSide} />
      </instancedMesh>
      <instancedMesh ref={coreRef} args={[core, undefined, Math.max(1, groups.unknown.length)]} renderOrder={5} {...handlers(groups.unknown)}>
        <meshBasicMaterial transparent opacity={0.9} depthWrite={false} />
      </instancedMesh>
    </group>
  );
}

/**
 * Density as a translucent texture over the grid's ground (the display's),
 * its last column and row cut at the ground's edge like the 2D stand-in's
 * cells (`densityCells`). `scaleMax` is shared by the panels being compared
 * so that equal colours mean equal density.
 */
export function DensitySurface({ grid, side, scaleMax }: { grid: DensityGrid; side: CourtSide; scaleMax: number }) {
  const texture = useMemo(() => {
    const data = new Uint8Array(grid.cols * grid.rows * 4);
    const ramp = DENSITY_RAMP[side];
    for (let i = 0; i < grid.values.length; i++) {
      const v = scaleMax > 0 ? grid.values[i] / scaleMax : 0;
      if (v < DENSITY_FLOOR) continue;
      // Texture colours are sRGB bytes, the same as the 2D stand-in's.
      const { rgb, alpha } = densityStyle(ramp, v);
      data[i * 4] = rgb[0];
      data[i * 4 + 1] = rgb[1];
      data[i * 4 + 2] = rgb[2];
      data[i * 4 + 3] = Math.round(alpha * 255);
    }
    const t = new THREE.DataTexture(data, grid.cols, grid.rows, THREE.RGBAFormat);
    t.colorSpace = THREE.SRGBColorSpace;
    t.magFilter = THREE.LinearFilter;
    t.minFilter = THREE.LinearFilter;
    // The plane is the ground; the grid's whole cells may reach past it, and the part beyond is left off.
    const { minX, maxX, minY, maxY } = grid.ground;
    t.repeat.set((maxX - minX) / (grid.cols * grid.cellM), (maxY - minY) / (grid.rows * grid.cellM));
    t.needsUpdate = true;
    return t;
  }, [grid, side, scaleMax]);
  useEffect(() => () => texture.dispose(), [texture]);
  const { minX, maxX, minY, maxY } = grid.ground;
  return (
    <mesh position={[(minX + maxX) / 2, (minY + maxY) / 2, 0.008]} renderOrder={2}>
      <planeGeometry args={[maxX - minX, maxY - minY]} />
      <meshBasicMaterial map={texture} transparent depthWrite={false} />
    </mesh>
  );
}
