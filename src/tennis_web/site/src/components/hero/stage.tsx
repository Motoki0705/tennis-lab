"use client";

import { Canvas, useFrame, useThree } from "@react-three/fiber";
import { useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";

import { loadRallyScene, type RallyScene } from "@/lib/scene-asset";
import { useReducedMotion } from "@/lib/use-reduced-motion";

import { StageView } from "./stage-view";

const MAX_DPR = 1.75;

function Composition({ scene, still }: { scene: RallyScene | null; still: boolean }) {
  const width = useThree((s) => s.size.width);
  const height = useThree((s) => s.size.height);
  const invalidate = useThree((s) => s.invalidate);
  const view = useMemo(() => new StageView(still), [still]);

  useEffect(() => () => view.dispose(), [view]);
  useLayoutEffect(() => {
    view.resize(width, height);
    invalidate();
  }, [view, width, height, invalidate]);
  useEffect(() => {
    view.setRally(scene);
    invalidate();
  }, [view, scene, invalidate]);
  // A positive priority hands rendering to the view, which draws both scenes.
  useFrame(({ gl }, delta) => view.render(gl, delta), 1);
  return null;
}

/** Lowers the pixel ratio when the device cannot hold ~45 fps. */
function AdaptiveResolution({ still }: { still: boolean }) {
  const setDpr = useThree((s) => s.setDpr);
  const sample = useRef({ frames: 0, time: 0, warmup: 1.5, dpr: 0 });
  useFrame(({ viewport }, delta) => {
    const w = sample.current;
    if (still) return;
    if (w.dpr === 0) w.dpr = viewport.dpr;
    if (w.warmup > 0) {
      w.warmup -= delta;
      return;
    }
    w.frames += 1;
    w.time += delta;
    if (w.time < 2) return;
    const fps = w.frames / w.time;
    w.frames = 0;
    w.time = 0;
    if (fps < 45 && w.dpr > 1) {
      w.dpr = Math.max(1, w.dpr - 0.5);
      setDpr(w.dpr);
    }
  });
  return null;
}

export default function Stage() {
  const reduced = useReducedMotion();
  const host = useRef<HTMLDivElement>(null);
  const [scene, setScene] = useState<RallyScene | null>(null);
  const [visible, setVisible] = useState(true);
  const [ready, setReady] = useState(false);

  useEffect(() => {
    const controller = new AbortController();
    loadRallyScene("/scene/rally.json", controller.signal).then(setScene, (error: unknown) => {
      if (!controller.signal.aborted) console.error("The rally reconstruction could not be loaded.", error);
    });
    return () => controller.abort();
  }, []);

  // Stop drawing while the stage is scrolled out of view.
  useEffect(() => {
    const element = host.current;
    if (!element) return;
    const observer = new IntersectionObserver(([entry]) => setVisible(entry.isIntersecting));
    observer.observe(element);
    return () => observer.disconnect();
  }, []);

  const frameloop = !visible ? "never" : reduced ? "demand" : "always";

  return (
    <div
      ref={host}
      aria-hidden="true"
      data-testid="stage"
      data-rally={scene ? "loaded" : "pending"}
      data-frameloop={frameloop}
      className="absolute inset-0 transition-opacity duration-[1600ms] ease-out motion-reduce:transition-none"
      style={{ opacity: ready ? 1 : 0 }}
    >
      <Canvas
        frameloop={frameloop}
        dpr={[1, MAX_DPR]}
        gl={{ antialias: true, alpha: true, powerPreference: "high-performance" }}
        flat
        onCreated={({ gl }) => {
          gl.setClearColor(0x000000, 0);
          setReady(true);
        }}
      >
        <Composition scene={scene} still={reduced} />
        <AdaptiveResolution still={reduced} />
      </Canvas>
    </div>
  );
}
