import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";

import { courtToWorld, type GroundRect, worldToCourt } from "@/lib/viz3d/coords";
import { type BenchmarkSummary, FrameMeter } from "@/lib/viz3d/perf";
import { type CameraPose, clampOrbitTarget, orbitLimits, poseDistance, presetPose, type ViewFocus, type ViewPreset } from "@/lib/viz3d/view";

const TRANSITION_SEC = 0.7;
/** Longest step a preset transition takes per frame: after an idle pause the glide still plays. */
const MAX_STEP_SEC = 1 / 20;
export const BENCHMARK_SEC = 4;
/** Rounding allowed between a preset's distance and the limits computed from it. */
const DISTANCE_EPS_M = 1e-6;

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
  private activePreset: ViewPreset | null = null;
  private options: RigOptions | null = null;
  private element: HTMLElement | null = null;
  private framing: { aspect: number; focus: ViewFocus | null } | null = null;

  /** Builds the controls without touching the DOM: listeners come and go with `attach`/`detach`. */
  constructor(private readonly camera: THREE.PerspectiveCamera) {
    this.controls = new OrbitControls(camera);
    this.controls.dampingFactor = 0.12;
    this.controls.maxPolarAngle = Math.PI / 2 - 0.04;
    this.controls.screenSpacePanning = true;
    // Once the user orbits manually, a resize keeps their view instead of snapping back to the preset.
    this.controls.addEventListener("start", () => {
      this.activePreset = null;
    });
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

  /**
   * What the presets fit: the aspect of the canvas (or of one panel) and the
   * focus, and the ground drawn. The orbit's distance range and the far plane
   * follow from the same presets (`orbitLimits`), so no preset is pulled in,
   * cut off or clipped.
   */
  setFraming(aspect: number, focus: ViewFocus | null, ground: GroundRect) {
    const aspectChanged = this.framing !== null && this.framing.aspect !== aspect;
    const limits = orbitLimits(aspect, focus, ground);
    this.framing = { aspect, focus };
    this.controls.minDistance = limits.minDistance;
    this.controls.maxDistance = limits.maxDistance;
    if (this.camera.far !== limits.far) {
      this.camera.far = limits.far;
      this.camera.updateProjectionMatrix();
    }
    // Keep the chosen preset fitted when the viewport aspect changes, until the user orbits manually.
    if (aspectChanged && this.placed && this.activePreset !== null) {
      this.goTo(presetPose(this.activePreset, aspect, focus), false);
    }
  }

  /** Moves to a preset fitted to the framing (`setFraming` first); the first placement and "reduce motion" jump, others glide. */
  goToPreset(preset: ViewPreset, animate: boolean) {
    if (!this.framing) throw new Error("OrbitRig.setFraming must come before a preset");
    this.activePreset = preset;
    this.goTo(presetPose(preset, this.framing.aspect, this.framing.focus), animate);
  }

  private goTo(pose: CameraPose, animate: boolean) {
    const distance = poseDistance(pose);
    const { minDistance, maxDistance } = this.controls;
    if (distance < minDistance - DISTANCE_EPS_M || distance > maxDistance + DISTANCE_EPS_M) {
      throw new Error(`A preset at ${distance} m is outside the orbit's range ${minDistance}..${maxDistance} m`);
    }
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
    this.activePreset = null;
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
    // Keep the orbit centre over the stage, where the presets aim too.
    const target = this.controls.target;
    target.set(...courtToWorld(clampOrbitTarget(worldToCourt([target.x, target.y, target.z]))));
    return this.controls.update(Math.min(delta, MAX_STEP_SEC)) || moving;
  }
}
