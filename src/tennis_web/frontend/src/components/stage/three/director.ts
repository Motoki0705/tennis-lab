import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";

import { COURT } from "@/lib/court/geometry";
import type { CameraPose, Vec3 } from "@/lib/stage/camera";
import { courtToWorld } from "@/lib/stage/coords";

const GLIDE_SEC = 1.1;
/** Longest step of one frame: after an idle pause a glide still plays from its start. */
const MAX_STEP_SEC = 1 / 20;
/** How far the middle of the picture may be moved by hand; a fitted view may look below the ground to clear the controls. */
const REACH = { x: COURT.doublesHalfWidth + 6, y: COURT.halfLength + 6, z: 8 };

interface Orbit {
  target: THREE.Vector3;
  radius: number;
  /** Around the vertical and up from the horizon, in radians. */
  azimuth: number;
  elevation: number;
  fov: number;
}

const world = (point: Vec3) => new THREE.Vector3(...courtToWorld(point));

function orbitOf(position: THREE.Vector3, target: THREE.Vector3, fov: number): Orbit {
  const offset = position.clone().sub(target);
  const radius = offset.length();
  return { target: target.clone(), radius, azimuth: Math.atan2(offset.x, offset.z), elevation: Math.asin(THREE.MathUtils.clamp(offset.y / radius, -1, 1)), fov };
}

/** The way around the vertical from one angle to another, at most half a turn. */
const turnTo = (from: number, to: number) => THREE.MathUtils.euclideanModulo(to - from + Math.PI, 2 * Math.PI) - Math.PI;

/**
 * The stage's camera, outside React: it glides between views around their
 * subject, travels along with a followed player, and hands over to the
 * person's own orbit at any time.
 */
export class CameraDirector {
  readonly controls: OrbitControls;
  private glide: { from: Orbit; to: Orbit; t: number } | null = null;
  private placed = false;
  private element: HTMLElement | null = null;
  private onManual: (() => void) | null = null;
  private touchAction = "pan-y";
  private subject: THREE.Vector3 | null = null;
  private zoomByWheel = false;
  private readonly onWheel = (event: WheelEvent) => {
    // A plain wheel scrolls the page until the stage has been clicked; a trackpad pinch always zooms.
    this.controls.enableZoom = this.zoomByWheel || event.ctrlKey;
  };

  /** Builds the controls without touching the DOM: listeners come and go with `attach` and `detach`. */
  constructor(private readonly camera: THREE.PerspectiveCamera) {
    this.controls = new OrbitControls(camera);
    this.controls.dampingFactor = 0.12;
    this.controls.enableDamping = true;
    this.controls.maxPolarAngle = Math.PI / 2 - 0.035;
    this.controls.minDistance = 1.4;
    this.controls.maxDistance = 90;
    this.controls.rotateSpeed = 0.75;
    this.controls.zoomToCursor = true;
    this.controls.addEventListener("start", () => {
      this.glide = null;
      this.onManual?.();
    });
  }

  /** `onManual` is told when the person takes the camera. */
  attach(element: HTMLElement, onManual: () => void) {
    if (this.element) throw new Error("The camera is already attached to a canvas.");
    element.addEventListener("wheel", this.onWheel, { capture: true, passive: true });
    this.controls.connect(element);
    this.element = element;
    this.onManual = onManual;
    element.style.touchAction = this.touchAction;
  }

  detach() {
    if (!this.element) throw new Error("The camera is not attached to a canvas.");
    this.controls.disconnect();
    this.element.removeEventListener("wheel", this.onWheel, { capture: true });
    this.element = null;
    this.onManual = null;
  }

  /** In the page a vertical swipe scrolls on; in full screen every gesture moves the camera. */
  configure({ wheelZoom, fullTouch }: { wheelZoom: boolean; fullTouch: boolean }) {
    this.zoomByWheel = wheelZoom;
    this.controls.enableZoom = true;
    this.touchAction = fullTouch ? "none" : "pan-y";
    if (this.element) this.element.style.touchAction = this.touchAction;
  }

  /** Glides to a view, or jumps there for the first view and for people who reduce motion. */
  show(pose: CameraPose, animate: boolean) {
    this.controls.enabled = true;
    const to = orbitOf(world(pose.position), world(pose.target), pose.fovDeg);
    if (!animate || !this.placed) {
      this.apply(to);
      this.glide = null;
      this.placed = true;
      return;
    }
    this.glide = { from: orbitOf(this.camera.position, this.controls.target, this.camera.fov), to, t: 0 };
  }

  /** Shows the view that keeps fitting the canvas after its shape changed. */
  refit(pose: CameraPose) {
    if (this.glide) this.glide.to = orbitOf(world(pose.position), world(pose.target), pose.fovDeg);
    else this.show(pose, false);
  }

  /** The player the camera travels with, or null to stay. */
  follow(point: Vec3 | null, delta: number) {
    if (point === null) {
      this.subject = null;
      return;
    }
    const here = world(point);
    if (this.subject === null) {
      this.subject = here;
      return;
    }
    const step = here.sub(this.subject).multiplyScalar(1 - Math.exp(-delta * 6));
    this.subject.add(step);
    this.camera.position.add(step);
    this.controls.target.add(step);
    this.glide?.from.target.add(step);
    this.glide?.to.target.add(step);
  }

  /**
   * Turns to look from one point to another, for the player's own view, or
   * looks there at once for people who reduce motion; the orbit rests
   * meanwhile. True while the view is still turning.
   */
  look(eye: Vec3, toward: Vec3, fovDeg: number, delta: number, animate: boolean): boolean {
    this.glide = null;
    this.placed = true;
    this.controls.enabled = false;
    const { position } = this.camera;
    const { target } = this.controls;
    const [from, to] = [world(eye), world(toward)];
    const near = animate ? 1 - Math.exp(-delta * 9) : 1;
    position.lerp(from, Math.min(1, near * 2));
    target.lerp(to, near);
    const fov = THREE.MathUtils.lerp(this.camera.fov, fovDeg, near);
    const turning = position.distanceTo(from) > 0.002 || target.distanceTo(to) > 0.005 || Math.abs(fov - fovDeg) > 0.05;
    if (!turning) {
      position.copy(from);
      target.copy(to);
    }
    this.camera.lookAt(target);
    this.setFov(turning ? fov : fovDeg);
    return turning;
  }

  private setFov(fov: number) {
    if (this.camera.fov === fov) return;
    this.camera.fov = fov;
    this.camera.updateProjectionMatrix();
  }

  private apply({ target, radius, azimuth, elevation, fov }: Orbit) {
    this.camera.position.set(Math.sin(azimuth) * Math.cos(elevation), Math.sin(elevation), Math.cos(azimuth) * Math.cos(elevation)).multiplyScalar(radius).add(target);
    this.controls.target.copy(target);
    this.camera.lookAt(target);
    this.setFov(fov);
  }

  /** One frame; true while the camera is still moving. */
  update(delta: number): boolean {
    if (!this.controls.enabled) return false;
    const glide = this.glide;
    if (glide) {
      glide.t = Math.min(1, glide.t + Math.min(delta, MAX_STEP_SEC) / GLIDE_SEC);
      const e = glide.t < 0.5 ? 4 * glide.t ** 3 : 1 - (-2 * glide.t + 2) ** 3 / 2;
      const { from, to } = glide;
      this.apply({
        target: from.target.clone().lerp(to.target, e), radius: from.radius * (to.radius / from.radius) ** e, fov: THREE.MathUtils.lerp(from.fov, to.fov, e),
        azimuth: from.azimuth + turnTo(from.azimuth, to.azimuth) * e, elevation: THREE.MathUtils.lerp(from.elevation, to.elevation, e),
      });
      if (glide.t >= 1) this.glide = null;
      return true;
    }
    const { target } = this.controls;
    target.set(THREE.MathUtils.clamp(target.x, -REACH.x, REACH.x), THREE.MathUtils.clamp(target.y, -REACH.z, REACH.z), THREE.MathUtils.clamp(target.z, -REACH.y, REACH.y));
    return this.controls.update(Math.min(delta, MAX_STEP_SEC));
  }
}
