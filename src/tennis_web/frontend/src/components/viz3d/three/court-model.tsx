"use client";

import { useEffect, useMemo } from "react";
import * as THREE from "three";

import { COURT } from "@/lib/court/geometry";
import { type GroundRect, NET } from "@/lib/viz3d/coords";
import { SIDE_COLOR, STAGE } from "@/lib/viz3d/palette";

const LINE_WIDTH = 0.05;
const LIFT = 0.003;

/** Flat quads for the court lines, merged into one geometry (court frame, z up). */
function courtLineGeometry(): THREE.BufferGeometry {
  const hl = COURT.halfLength;
  const dw = COURT.doublesHalfWidth;
  const sw = COURT.singlesHalfWidth;
  const sl = COURT.serviceLineFromNet;
  const segments: [number, number, number, number][] = [
    [-dw, -hl, dw, -hl],
    [-dw, hl, dw, hl],
    [-dw, -hl, -dw, hl],
    [dw, -hl, dw, hl],
    [-sw, -hl, -sw, hl],
    [sw, -hl, sw, hl],
    [-sw, -sl, sw, -sl],
    [-sw, sl, sw, sl],
    [0, -sl, 0, sl],
    [0, -hl, 0, -hl + 0.15],
    [0, hl, 0, hl - 0.15],
  ];
  const positions: number[] = [];
  const h = LINE_WIDTH / 2;
  for (const [x0, y0, x1, y1] of segments) {
    const len = Math.hypot(x1 - x0, y1 - y0);
    const [dx, dy] = [(x1 - x0) / len, (y1 - y0) / len];
    // Extend each line by half a width so corners close.
    const [ax, ay, bx, by] = [x0 - dx * h, y0 - dy * h, x1 + dx * h, y1 + dy * h];
    // Left normal, so every quad winds counter-clockwise seen from above (front face).
    const [nx, ny] = [-dy * h, dx * h];
    const quad = [
      [ax - nx, ay - ny],
      [bx - nx, by - ny],
      [bx + nx, by + ny],
      [ax - nx, ay - ny],
      [bx + nx, by + ny],
      [ax + nx, ay + ny],
    ];
    for (const [x, y] of quad) positions.push(x, y, LIFT);
  }
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
  return geometry;
}

/** Net strands every 0.25 m and the band, as line segments in the y = 0 plane. */
function netStrandGeometry(): THREE.BufferGeometry {
  const span = COURT.doublesHalfWidth + NET.postOffsetM;
  const positions: number[] = [];
  for (let x = -span + 0.25; x < span; x += 0.25) positions.push(x, 0, 0.02, x, 0, NET.heightM);
  for (let z = 0.25; z < NET.heightM; z += 0.25) positions.push(-span, 0, z, span, 0, z);
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
  return geometry;
}

/** A letter behind each baseline, so the ends are recognisable from any angle. */
function endLabelTexture(letter: string, color: string): THREE.CanvasTexture {
  const size = 128;
  const canvas = document.createElement("canvas");
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext("2d");
  if (!ctx) throw new Error("2D canvas is not available for the end labels");
  ctx.fillStyle = color;
  ctx.font = `700 ${size * 0.8}px system-ui, sans-serif`;
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText(letter, size / 2, size / 2 + size * 0.04);
  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.anisotropy = 4;
  return texture;
}

/** The soft tennis court, the net and the end labels on the display's ground (`CourtFrame.ground`), in court metres. */
export function CourtModel({ ground }: { ground: GroundRect }) {
  const lines = useMemo(() => courtLineGeometry(), []);
  const strands = useMemo(() => netStrandGeometry(), []);
  const labels = useMemo(() => ({ A: endLabelTexture("A", SIDE_COLOR.A), B: endLabelTexture("B", SIDE_COLOR.B) }), []);
  useEffect(
    () => () => {
      lines.dispose();
      strands.dispose();
      labels.A.dispose();
      labels.B.dispose();
    },
    [lines, strands, labels],
  );
  const span = COURT.doublesHalfWidth + NET.postOffsetM;
  const labelY = COURT.halfLength + 1.3;
  return (
    <group name="court">
      {/* The ground layers are painted in order without depth writes, so they never flicker against each other. */}
      <mesh position={[(ground.minX + ground.maxX) / 2, (ground.minY + ground.maxY) / 2, 0]} renderOrder={-3}>
        <planeGeometry args={[ground.maxX - ground.minX, ground.maxY - ground.minY]} />
        <meshBasicMaterial color={STAGE.apron} depthWrite={false} />
      </mesh>
      <mesh renderOrder={-2}>
        <planeGeometry args={[2 * COURT.doublesHalfWidth, 2 * COURT.halfLength]} />
        <meshBasicMaterial color={STAGE.court} depthWrite={false} />
      </mesh>
      <mesh geometry={lines} renderOrder={-1}>
        <meshBasicMaterial color={STAGE.line} transparent opacity={0.9} depthWrite={false} />
      </mesh>
      {(["A", "B"] as const).map((side) => (
        // A sprite always faces the camera, so the end letter reads upright from every view.
        <sprite key={side} position={[0, side === "A" ? -labelY : labelY, 0.55]} scale={[0.7, 0.7, 1]} renderOrder={-1}>
          <spriteMaterial map={labels[side]} transparent opacity={0.75} depthWrite={false} />
        </sprite>
      ))}
      <group name="net">
        <mesh position={[0, 0, NET.heightM / 2]} rotation={[Math.PI / 2, 0, 0]}>
          <planeGeometry args={[2 * span, NET.heightM]} />
          <meshBasicMaterial color={STAGE.netMesh} transparent opacity={0.42} side={THREE.DoubleSide} depthWrite={false} />
        </mesh>
        <lineSegments geometry={strands}>
          <lineBasicMaterial color={STAGE.net} transparent opacity={0.22} depthWrite={false} />
        </lineSegments>
        <mesh position={[0, 0, NET.heightM - 0.03]}>
          <boxGeometry args={[2 * span, 0.02, 0.06]} />
          <meshBasicMaterial color={STAGE.net} />
        </mesh>
        {[-span, span].map((x) => (
          <mesh key={x} position={[x, 0, (NET.heightM + 0.05) / 2]} rotation={[Math.PI / 2, 0, 0]}>
            <cylinderGeometry args={[0.04, 0.04, NET.heightM + 0.05, 12]} />
            <meshBasicMaterial color={STAGE.net} />
          </mesh>
        ))}
      </group>
    </group>
  );
}
