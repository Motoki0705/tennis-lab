import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";

import { courtToWorld, STAGE_EXTENT } from "@/lib/viz3d/coords";
import { type FrameSummary, summarizeFrames } from "@/lib/viz3d/perf";
import type { CameraPose } from "@/lib/viz3d/view";

const TRANSITION_SEC = 0.7;
export const BENCHMARK_SEC = 4;

export interface RigOptions {
  interactive: boolean;
  wheelZoom: boolean;
  coarsePointer: boolean;
  reducedMotion: boolean;
}

/**
 * Orbit controls, preset transitions and the benchmark orbit, outside React.
 * The component drives it from effects and the frame loop.
 */
export class OrbitRig {
  readonly controls: OrbitControls;
  private transition: { from: THREE.Vector3; to: THREE.Vector3; fromTarget: THREE.Vector3; toTarget: THREE.Vector3; t: number } | null = null;
  private benchmark: { elapsed: number; intervals: number[]; last: number; done: (s: FrameSummary | null) => void } | null = null;
  private placed = false;

  constructor(
    private readonly camera: THREE.Camera,
    private readonly element: HTMLElement,
  ) {
    this.controls = new OrbitControls(camera, element);
    this.controls.dampingFactor = 0.12;
    this.controls.minDistance = 2.5;
    this.controls.maxDistance = 70;
    this.controls.maxPolarAngle = Math.PI / 2 - 0.04;
    this.controls.screenSpacePanning = true;
  }

  configure(o: RigOptions) {
    this.controls.enabled = o.interactive;
    this.controls.enableZoom = o.wheelZoom || o.coarsePointer;
    this.controls.enableDamping = !o.reducedMotion;
    this.controls.zoomToCursor = !o.coarsePointer;
    // OrbitControls sets touch-action: none; keep page scrolling until the user turns orbiting on.
    this.element.style.touchAction = o.interactive ? "none" : "pan-y";
  }

  /** Moves to a pose; the first placement and "reduce motion" jump, others glide. */
  goTo(pose: CameraPose, animate: boolean) {
    const to = new THREE.Vector3(...courtToWorld(pose.position));
    const toTarget = new THREE.Vector3(...courtToWorld(pose.target));
    if (!animate || !this.placed) {
      this.camera.position.copy(to);
      this.controls.target.copy(toTarget);
      this.controls.update();
      this.transition = null;
      this.placed = true;
      return;
    }
    this.transition = { from: this.camera.position.clone(), to, fromTarget: this.controls.target.clone(), toTarget, t: 0 };
  }

  startBenchmark(done: (summary: FrameSummary | null) => void) {
    this.benchmark = { elapsed: 0, intervals: [], last: performance.now(), done };
  }

  /** Advances one frame; true while the camera is still moving (the caller keeps rendering). */
  update(delta: number): boolean {
    let moving = false;
    const tr = this.transition;
    if (tr) {
      tr.t = Math.min(1, tr.t + delta / TRANSITION_SEC);
      const e = 1 - (1 - tr.t) ** 3;
      this.camera.position.lerpVectors(tr.from, tr.to, e);
      this.controls.target.lerpVectors(tr.fromTarget, tr.toTarget, e);
      if (tr.t >= 1) this.transition = null;
      moving = true;
    }
    const bench = this.benchmark;
    if (bench) {
      const now = performance.now();
      bench.intervals.push(now - bench.last);
      bench.last = now;
      bench.elapsed += delta;
      const offset = this.camera.position.clone().sub(this.controls.target);
      offset.applyAxisAngle(new THREE.Vector3(0, 1, 0), delta * ((2 * Math.PI) / BENCHMARK_SEC));
      this.camera.position.copy(this.controls.target).add(offset);
      if (bench.elapsed >= BENCHMARK_SEC) {
        this.benchmark = null;
        // The first interval includes the wait before the measurement started.
        bench.done(summarizeFrames(bench.intervals.slice(1)));
      }
      moving = true;
    }
    // Keep the orbit centre over the stage (world: x across, y up, z = -court y).
    const target = this.controls.target;
    target.x = THREE.MathUtils.clamp(target.x, -STAGE_EXTENT.halfWidth, STAGE_EXTENT.halfWidth);
    target.y = THREE.MathUtils.clamp(target.y, 0, 3);
    target.z = THREE.MathUtils.clamp(target.z, -STAGE_EXTENT.halfLength, STAGE_EXTENT.halfLength);
    return this.controls.update(delta) || moving;
  }

  dispose() {
    this.controls.dispose();
  }
}
