"use client";

import { useEffect, useMemo } from "react";
import * as THREE from "three";

import { STAGE } from "@/lib/viz3d/palette";

/** Label height in court metres. */
const LABEL_HEIGHT_M = 0.75;

/** A text texture sized to its text, so long labels are not clipped. */
function labelTexture(text: string): { texture: THREE.CanvasTexture; aspect: number } {
  const canvas = document.createElement("canvas");
  const ctx = canvas.getContext("2d");
  if (!ctx) throw new Error("2D canvas is not available for the axis labels");
  const font = "600 40px system-ui, sans-serif";
  ctx.font = font;
  canvas.width = Math.ceil(ctx.measureText(text).width) + 12;
  canvas.height = 64;
  // Resizing resets the context state.
  ctx.font = font;
  ctx.fillStyle = STAGE.ink;
  ctx.textBaseline = "middle";
  ctx.fillText(text, 6, 34);
  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  return { texture, aspect: canvas.width / canvas.height };
}

/** Labels start just beyond each arrow tip (left edge anchored), so the far end letter stays clear. */
const AXES = [
  { dir: [1, 0, 0], label: "+x（Aから見て右）", offset: [0.3, 0, 0.25] },
  { dir: [0, 1, 0], label: "+y（B側へ）", offset: [0.3, 0.2, 0.25] },
  { dir: [0, 0, 1], label: "+z（上）", offset: [0.3, 0, 0] },
] as const;

/** Arrows for +x, +y and +z from the net centre, with labels, in court metres. */
export function CoordinateAxes({ length = 3 }: { length?: number }) {
  const items = useMemo(
    () =>
      AXES.map((axis) => {
        const dir = new THREE.Vector3(...axis.dir);
        const arrow = new THREE.ArrowHelper(dir, new THREE.Vector3(0, 0, 0.02), length, STAGE.ink, 0.35, 0.18);
        const { texture, aspect } = labelTexture(axis.label);
        const sprite = new THREE.Sprite(new THREE.SpriteMaterial({ map: texture, depthTest: false, transparent: true }));
        sprite.center.set(0, 0.5);
        sprite.scale.set(LABEL_HEIGHT_M * aspect, LABEL_HEIGHT_M, 1);
        sprite.position.copy(dir.clone().multiplyScalar(length)).add(new THREE.Vector3(...axis.offset));
        sprite.renderOrder = 10;
        return { arrow, sprite, texture };
      }),
    [length],
  );
  useEffect(
    () => () =>
      items.forEach(({ arrow, sprite, texture }) => {
        arrow.dispose();
        sprite.material.dispose();
        texture.dispose();
      }),
    [items],
  );
  return (
    <group name="axes">
      {items.map(({ arrow, sprite }, i) => (
        <group key={i}>
          <primitive object={arrow} />
          <primitive object={sprite} />
        </group>
      ))}
    </group>
  );
}
