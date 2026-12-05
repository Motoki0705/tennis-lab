"use client";

import { useFrame, useThree } from "@react-three/fiber";
import { useEffect, useLayoutEffect, useRef, useState } from "react";

import { type PanelLayout, panelRect } from "@/lib/viz3d/panels";
import { presetPose, type FrameState } from "@/lib/viz3d/view";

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
  const panel = layout ? panelRect(layout, size.width, size.height, 0) : { w: size.width, h: size.height };
  const aspect = panel.w / Math.max(1, panel.h);
  // The rig holds no DOM listeners: Strict Mode may build a second one and drop it.
  const [rig] = useState(() => new OrbitRig(camera));
  const aspectRef = useRef(aspect);
  useEffect(() => {
    aspectRef.current = aspect;
  }, [aspect]);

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

  const { interactive, wheelZoom, coarsePointer, reducedMotion, view, viewNonce, focus, benchmarkNonce, onBenchmark, visible } = frame;
  useEffect(() => {
    rig.configure({ interactive, wheelZoom, coarsePointer, reducedMotion });
  }, [rig, interactive, wheelZoom, coarsePointer, reducedMotion]);

  // Only explicit view changes move the camera; a resize keeps the user's orbit.
  useLayoutEffect(() => {
    rig.goTo(presetPose(view, aspectRef.current, focus), !reducedMotion);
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
