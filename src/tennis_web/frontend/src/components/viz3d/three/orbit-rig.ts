import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";

import { courtToWorld, STAGE_EXTENT } from "@/lib/viz3d/coords";
import { type BenchmarkSummary, FrameMeter } from "@/lib/viz3d/perf";
import type { CameraPose } from "@/lib/viz3d/view";

const TRANSITION_SEC = 0.7;
/** Longest step a preset transition takes per frame: after an idle pause the glide still plays. */
const MAX_STEP_SEC = 1 / 20;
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
  private benchmark: { meter: FrameMeter; done: (s: BenchmarkSummary | null) => void } | null = null;
  private placed = false;
  private options: RigOptions | null = null;
  private element: HTMLElement | null = null;

  /** Builds the controls without touching the DOM: listeners come and go with `attach`/`detach`. */
  constructor(private readonly camera: THREE.Camera) {
    this.controls = new OrbitControls(camera);
    this.controls.dampingFactor = 0.12;
    this.controls.minDistance = 2.5;
    this.controls.maxDistance = 70;
    this.controls.maxPolarAngle = Math.PI / 2 - 0.04;
    this.controls.screenSpacePanning = true;
  }

  /** Adds the DOM listeners (pointer, wheel, the document's key capture) to the canvas. */
  attach(element: HTMLElement) {
    if (this.element) throw new Error("OrbitRig is already attached");
    this.controls.connect(element);
    this.element = element;
    this.applyTouchAction();
  }

  /** Removes every listener `attach` added and gives the canvas its touch scrolling back. */
  detach() {
    if (!this.element) throw new Error("OrbitRig is not attached");
    this.controls.disconnect();
    this.element = null;
  }

  configure(o: RigOptions) {
    this.options = o;
    this.controls.enabled = o.interactive;
    this.controls.enableZoom = o.wheelZoom || o.coarsePointer;
    this.controls.enableDamping = !o.reducedMotion;
    this.controls.zoomToCursor = !o.coarsePointer;
    this.applyTouchAction();
  }

  /** OrbitControls sets touch-action: none on connect; keep page scrolling until the user turns orbiting on. */
  private applyTouchAction() {
    if (this.element && this.options) this.element.style.touchAction = this.options.interactive ? "none" : "pan-y";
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

  startBenchmark(done: (summary: BenchmarkSummary | null) => void) {
    this.benchmark = { meter: new FrameMeter(BENCHMARK_SEC * 1000), done };
  }

  /** Drawing stopped (off screen, hidden tab): the running benchmark leaves the stop out until `resumeBenchmark`. */
  pauseBenchmark() {
    this.benchmark?.meter.pause();
  }

  resumeBenchmark() {
    this.benchmark?.meter.resume();
  }

  /**
   * Advances one frame; true while the camera is still moving (the caller
   * keeps rendering). `delta` is the renderer clock's step, which spans any
   * idle time before this frame, so it is capped for the glide and not used
   * by the benchmark.
   */
  update(delta: number, nowMs: number): boolean {
    let moving = false;
    const tr = this.transition;
    if (tr) {
      tr.t = Math.min(1, tr.t + Math.min(delta, MAX_STEP_SEC) / TRANSITION_SEC);
      const e = 1 - (1 - tr.t) ** 3;
      this.camera.position.lerpVectors(tr.from, tr.to, e);
      this.controls.target.lerpVectors(tr.fromTarget, tr.toTarget, e);
      if (tr.t >= 1) this.transition = null;
      moving = true;
    }
    const bench = this.benchmark;
    if (bench) {
      const { stepSec, done } = bench.meter.tick(nowMs);
      const offset = this.camera.position.clone().sub(this.controls.target);
      offset.applyAxisAngle(new THREE.Vector3(0, 1, 0), stepSec * ((2 * Math.PI) / BENCHMARK_SEC));
      this.camera.position.copy(this.controls.target).add(offset);
      if (done) {
        this.benchmark = null;
        bench.done(bench.meter.summary());
      }
      moving = true;
    }
    // Keep the orbit centre over the stage (world: x across, y up, z = -court y).
    const target = this.controls.target;
    target.x = THREE.MathUtils.clamp(target.x, -STAGE_EXTENT.halfWidth, STAGE_EXTENT.halfWidth);
    target.y = THREE.MathUtils.clamp(target.y, 0, 3);
    target.z = THREE.MathUtils.clamp(target.z, -STAGE_EXTENT.halfLength, STAGE_EXTENT.halfLength);
    return this.controls.update(Math.min(delta, MAX_STEP_SEC)) || moving;
  }
}
