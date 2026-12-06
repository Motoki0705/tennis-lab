"use client";

import { useFrame, useThree } from "@react-three/fiber";
import { useEffect, useLayoutEffect, useRef, useState } from "react";
import * as THREE from "three";

import { framingAspect, type PanelLayout } from "@/lib/viz3d/panels";
import type { FrameState } from "@/lib/viz3d/view";

import { OrbitRig } from "./orbit-rig";

/**
 * Orbit controls plus the preset views. Rendering is on demand: the rig
 * invalidates only while the camera moves (a drag, damping, a preset
 * transition or the benchmark orbit).
 */
export function CameraRig({ frame, layout }: { frame: FrameState; layout: PanelLayout | null }) {
  const camera = useThree((s) => s.camera);
  const gl = useThree((s) => s.gl);
  const invalidate = useThree((s) => s.invalidate);
  const size = useThree((s) => s.size);
  const aspect = framingAspect(layout, size.width, size.height);
  // The rig holds no DOM listeners: Strict Mode may build a second one and drop it.
  const [rig] = useState(() => {
    if (!(camera instanceof THREE.PerspectiveCamera)) throw new Error("The stage camera must be a perspective camera");
    return new OrbitRig(camera);
  });

  // Listeners live exactly as long as this effect (declared before `configure`, which sets touch-action).
  const element = gl.domElement;
  useEffect(() => {
    rig.attach(element);
    return () => rig.detach();
  }, [rig, element]);

  useEffect(() => {
    const onChange = () => invalidate();
    rig.controls.addEventListener("change", onChange);
    return () => {
      rig.controls.removeEventListener("change", onChange);
    };
  }, [rig, invalidate]);

  const { interactive, wheelZoom, coarsePointer, reducedMotion, view, viewNonce, focus, ground, benchmarkNonce, onBenchmark, visible } = frame;
  useEffect(() => {
    rig.configure({ interactive, wheelZoom, coarsePointer, reducedMotion });
  }, [rig, interactive, wheelZoom, coarsePointer, reducedMotion]);

  // The framing (and the orbit's limits) follows the canvas; declared first, so a preset placed in the same commit fits it.
  useLayoutEffect(() => {
    rig.setFraming(aspect, focus, ground);
    invalidate();
  }, [rig, aspect, focus, ground, invalidate]);

  // Explicit view changes glide to the preset; a resize refits the active preset in `setFraming` and keeps manual orbits.
  useLayoutEffect(() => {
    rig.goToPreset(view, !reducedMotion);
    invalidate();
  }, [rig, view, viewNonce, focus, reducedMotion, invalidate]);

  const benchmarkDone = useRef(onBenchmark);
  useEffect(() => {
    benchmarkDone.current = onBenchmark;
  }, [onBenchmark]);
  useEffect(() => {
    if (benchmarkNonce === 0) return;
    rig.startBenchmark((summary) => benchmarkDone.current(summary));
    invalidate();
  }, [rig, benchmarkNonce, invalidate]);

  // Drawing stops off screen (`frameloop` never) and in a hidden tab: the benchmark leaves that time out,
  // and drawing resumes (the orbit goes on) once the canvas is back.
  useEffect(() => {
    if (!visible) {
      rig.pauseBenchmark();
      return;
    }
    const resume = () => {
      rig.resumeBenchmark();
      invalidate();
    };
    resume();
    const onVisibility = () => {
      if (document.hidden) rig.pauseBenchmark();
      else resume();
    };
    document.addEventListener("visibilitychange", onVisibility);
    return () => document.removeEventListener("visibilitychange", onVisibility);
  }, [rig, visible, invalidate]);

  useFrame((_, delta) => {
    if (rig.update(delta, performance.now())) invalidate();
  });

  return null;
}
