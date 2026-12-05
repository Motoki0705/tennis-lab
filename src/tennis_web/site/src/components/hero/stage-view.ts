import * as THREE from "three";

import type { RallyScene } from "@/lib/scene-asset";
import { fitDistance, stageLayout, type StageLayout } from "@/lib/stage-layout";

import { RallyReconstruction } from "./rally";
import { WaveRibbon } from "./ribbon";
import { advanceClock, createClock, loopFrame, setClock, STILL_ELAPSED } from "./stage-clock";

const RIBBON_FOV = 34;
const RALLY_FOV = 36;
/** Look-at point in three.js coordinates (court +y maps to -z): the middle of the rally. */
const RALLY_TARGET = new THREE.Vector3(0, 0.9, -3.2);
const RALLY_ELEVATION_DEG = 15;
const ORBIT_DEG = 9;
const ORBIT_PERIOD_S = 48;
const INTRO_SECONDS = 1.8;

function centerCamera(camera: THREE.PerspectiveCamera, width: number, height: number, cx: number, cy: number) {
  camera.aspect = width / height;
  camera.setViewOffset(width, height, width / 2 - cx, height / 2 - cy, width, height);
  camera.updateProjectionMatrix();
}

/** Horizontal and vertical extent of the rally volume seen from an azimuth. */
function rallyExtent(azimuthDeg: number): [number, number] {
  const a = (azimuthDeg * Math.PI) / 180;
  const e = (RALLY_ELEVATION_DEG * Math.PI) / 180;
  const length = 27;
  const width = 12;
  const horizontal = length * Math.abs(Math.sin(a)) + width * Math.abs(Math.cos(a));
  const depth = length * Math.abs(Math.cos(a)) + width * Math.abs(Math.sin(a));
  return [horizontal, depth * Math.sin(e) + 2.6 * Math.cos(e)];
}

/**
 * Two scenes on one canvas, each with its own camera whose optical axis is
 * shifted (setViewOffset) to its half of the screen. Both share one clock so
 * the ribbon and the rally keep the same tempo.
 */
export class StageView {
  private readonly ribbonScene = new THREE.Scene();
  private readonly rallyScene = new THREE.Scene();
  private readonly ribbonCamera = new THREE.PerspectiveCamera(RIBBON_FOV, 1, 0.1, 200);
  private readonly rallyCamera = new THREE.PerspectiveCamera(RALLY_FOV, 1, 1, 400);
  private readonly ribbon = new WaveRibbon();
  private readonly clock = createClock();
  private readonly resolution = new THREE.Vector2(1, 1);
  private readonly still: boolean;
  private rally: RallyReconstruction | null = null;
  private rallyShownAt = -1;
  private layout: StageLayout = stageLayout(1, 1);
  private rallyDistance = 1;

  constructor(still: boolean) {
    this.still = still;
    if (still) setClock(this.clock, STILL_ELAPSED);
    this.ribbonScene.add(this.ribbon.object);
  }

  resize(width: number, height: number): void {
    const layout = stageLayout(width, height);
    centerCamera(this.ribbonCamera, width, height, layout.ribbon.centerX, layout.ribbon.centerY);
    this.ribbonCamera.position.set(0, 0, layout.narrow ? 19 : 15);
    this.ribbonCamera.lookAt(0, 0, 0);
    centerCamera(this.rallyCamera, width, height, layout.rally.centerX, layout.rally.centerY);
    const [ex, ey] = rallyExtent(layout.rally.azimuthDeg);
    this.rallyDistance = fitDistance(ex, ey, RALLY_FOV, width / height, layout.rally.widthShare, layout.rally.heightShare);
    this.layout = layout;
  }

  setRally(scene: RallyScene | null): void {
    if (this.rally) {
      this.rallyScene.remove(this.rally.object);
      this.rally.dispose();
    }
    this.rally = scene ? new RallyReconstruction(scene) : null;
    this.rallyShownAt = -1;
    if (this.rally) this.rallyScene.add(this.rally.object);
  }

  render(gl: THREE.WebGLRenderer, delta: number): void {
    if (!this.still) advanceClock(this.clock, delta);
    gl.getDrawingBufferSize(this.resolution);
    this.orbit();
    this.ribbon.update(this.clock.ribbonTime, this.layout.ribbon.fade, this.resolution);
    if (this.rally) {
      if (this.rallyShownAt < 0) this.rallyShownAt = this.clock.elapsed;
      const { frameCount, fps } = this.rally.scene;
      this.rally.update({
        frame: loopFrame(frameCount, fps, this.clock.rallyTime),
        intro: this.still ? 1 : Math.min(1, (this.clock.elapsed - this.rallyShownAt) / INTRO_SECONDS),
        still: this.still,
        fade: this.layout.rally.fade,
        resolution: this.resolution,
        camera: this.rallyCamera,
      });
    }
    gl.autoClear = false;
    gl.clear();
    gl.render(this.ribbonScene, this.ribbonCamera);
    gl.render(this.rallyScene, this.rallyCamera);
  }

  dispose(): void {
    this.ribbon.dispose();
    this.rally?.dispose();
  }

  private orbit(): void {
    const sway = ORBIT_DEG * Math.sin((2 * Math.PI * this.clock.elapsed) / ORBIT_PERIOD_S);
    const azimuth = ((this.layout.rally.azimuthDeg + sway) * Math.PI) / 180;
    const elevation = (RALLY_ELEVATION_DEG * Math.PI) / 180;
    const d = this.rallyDistance;
    this.rallyCamera.position.set(
      RALLY_TARGET.x + d * Math.cos(elevation) * Math.sin(azimuth),
      RALLY_TARGET.y + d * Math.sin(elevation),
      RALLY_TARGET.z + d * Math.cos(elevation) * Math.cos(azimuth),
    );
    this.rallyCamera.lookAt(RALLY_TARGET);
    this.rallyCamera.updateMatrixWorld();
  }
}
