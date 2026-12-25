"use client";

import { type RootState, useThree } from "@react-three/fiber";
import { type ReactNode, useLayoutEffect, useRef } from "react";
import * as THREE from "three";

import { Dots } from "./dots";
import { netMaterial } from "./night-court";
import { Ribbons } from "./ribbons";

/**
 * Keeps its children out of the picture until the browser has built their
 * shaders, which it does beside the page. Drawn at once, they would hold the
 * page until the last one is built: up to half a second.
 */
export function Prepared({ children, onReady }: { children: ReactNode; onReady?: () => void }) {
  const group = useRef<THREE.Group>(null);
  const gl = useThree((state) => state.gl);
  const scene = useThree((state) => state.scene);
  const camera = useThree((state) => state.camera);
  const invalidate = useThree((state) => state.invalidate);
  useLayoutEffect(() => {
    const part = group.current!;
    let current = true;
    part.visible = false;
    void gl.compileAsync(part, camera, scene).then(() => {
      if (!current) return;
      part.visible = true;
      invalidate();
      onReady?.();
    });
    return () => {
      current = false;
    };
  }, [gl, scene, camera, invalidate, onReady]);
  return <group ref={group}>{children}</group>;
}

/** One of each material whose shader is written in this folder, on the kind of object it is drawn with. */
function ownShaders(): THREE.Group {
  const dots = new Dots({ color: "#fff", size: 1, opacity: 1, hollow: 0, order: 0 });
  dots.setPoints([[0, 0, 0]]);
  return new THREE.Group().add(
    new THREE.Mesh(new THREE.PlaneGeometry(), netMaterial()),
    new Ribbons(dots.points.geometry, { width: 1, opacity: 1, tail: 0 }).mesh,
    dots.points,
  );
}

/**
 * Keeps every shader the canvas has built until the canvas itself goes.
 * three.js drops a shader with the last material that uses it, and each scene
 * brings its own materials: the next one would build the same shaders again.
 * One written here counts as the same only while a material with its text
 * lives, so one of each is built at once and never let go.
 */
export function keepShaders({ gl, scene, camera }: Pick<RootState, "gl" | "scene" | "camera">) {
  gl.compile(ownShaders(), camera, scene);
  const kept = new WeakSet<object>();
  scene.onAfterRender = () => {
    for (const program of gl.info.programs ?? []) {
      if (kept.has(program)) continue;
      kept.add(program);
      program.usedTimes++;
    }
  };
}
