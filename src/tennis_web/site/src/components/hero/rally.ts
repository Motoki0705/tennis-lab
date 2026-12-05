import * as THREE from "three";

import type { RallyScene, SceneEvent } from "@/lib/scene-asset";

import { courtSegments, netSegments } from "./court";
import { PALETTE } from "./palette";

const TRAIL_SAMPLES = 48;
const TRAIL_FRAMES = 15;
const LOOP_FADE_FRAMES = 12;
const RIPPLE_FRAMES = 26;
const RIPPLE_SEGMENTS = 72;
const MAX_RIPPLES = 3;
const BODY_ALPHA = 0.5;

const common = /* glsl */ `
uniform vec2 uResolution;
uniform vec4 uFade;
uniform float uOpacity;
float screenFade() {
  vec2 q = gl_FragCoord.xy / uResolution;
  return smoothstep(uFade.z, uFade.w, dot(q, uFade.xy));
}
`;

const pointVertex = /* glsl */ `
uniform float uPointSize;
uniform float uProjScale;
attribute float aSize;
attribute float aAlpha;
varying float vHeight;
varying float vAlpha;
void main() {
  vec4 mv = modelViewMatrix * vec4(position, 1.0);
  gl_Position = projectionMatrix * mv;
  gl_PointSize = clamp(uPointSize * aSize * uProjScale / -mv.z, 1.0, 48.0);
  vHeight = position.z;
  vAlpha = aAlpha;
}
`;

const bodyFragment = /* glsl */ `
${common}
uniform vec3 uMist;
uniform vec3 uIce;
uniform float uAlpha;
varying float vHeight;
varying float vAlpha;
void main() {
  float d = length(gl_PointCoord - 0.5);
  float disc = 1.0 - smoothstep(0.12, 0.5, d); // edge0 < edge1, inverted for a fall-off
  vec3 color = mix(uMist, uIce, smoothstep(0.1, 1.6, vHeight));
  gl_FragColor = vec4(color, disc * uAlpha * vAlpha * uOpacity * screenFade());
}
`;

const ballFragment = /* glsl */ `
${common}
uniform vec3 uBall;
uniform vec3 uIce;
varying float vAlpha;
void main() {
  float d = length(gl_PointCoord - 0.5) * 2.0;
  float core = 1.0 - smoothstep(0.08, 0.26, d);
  float halo = exp(-d * 4.5) * 0.55 * (1.0 - smoothstep(0.75, 1.0, d));
  vec3 color = mix(uBall, uIce, core * 0.55);
  gl_FragColor = vec4(color, (core + halo) * vAlpha * uOpacity * screenFade());
}
`;

const lineVertex = /* glsl */ `
attribute float aAlpha;
varying float vAlpha;
void main() {
  vAlpha = aAlpha;
  gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
}
`;

const lineFragment = /* glsl */ `
${common}
uniform vec3 uColor;
uniform float uAlpha;
varying float vAlpha;
void main() {
  gl_FragColor = vec4(uColor, vAlpha * uAlpha * uOpacity * screenFade());
}
`;

type Uniforms = Record<string, THREE.IUniform>;
type Fade = readonly [number, number, number, number];

function vec3(rgb: readonly [number, number, number]) {
  return new THREE.Vector3(rgb[0], rgb[1], rgb[2]);
}

function attribute(values: Float32Array, size: number, dynamic = false) {
  const result = new THREE.BufferAttribute(values, size);
  if (dynamic) result.setUsage(THREE.DynamicDrawUsage);
  return result;
}

function lerpInto(out: Float32Array, outOffset: number, data: Float32Array, frameA: number, frameB: number, t: number, stride: number) {
  const a = frameA * stride;
  const b = frameB * stride;
  for (let i = 0; i < stride; i++) out[outOffset + i] = data[a + i] + (data[b + i] - data[a + i]) * t;
}

function segmentsGeometry(groups: { segments: number[][]; alpha: number }[]) {
  const positions: number[] = [];
  const alphas: number[] = [];
  for (const { segments, alpha } of groups) {
    for (const s of segments) {
      positions.push(...s);
      alphas.push(alpha, alpha);
    }
  }
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
  geometry.setAttribute("aAlpha", new THREE.Float32BufferAttribute(alphas, 1));
  return geometry;
}

export interface RallyFrame {
  /** Fractional scene frame. */
  frame: number;
  /** 0-1 fade-in of the whole reconstruction. */
  intro: number;
  /** Render a still: no fade across the loop seam. */
  still: boolean;
  fade: Fade;
  resolution: THREE.Vector2;
  camera: THREE.PerspectiveCamera;
}

/**
 * The reconstructed rally: court lines, point-cloud bodies, the ball with a
 * short trail, the faint full path, and ripples where the ball bounced.
 * Everything is drawn translucent and additive so it sits behind the text.
 */
export class RallyReconstruction {
  readonly object = new THREE.Group();
  readonly scene: RallyScene;
  private readonly bodyStride: number;
  private readonly shared: Uniforms = {
    uResolution: { value: new THREE.Vector2(1, 1) },
    uFade: { value: new THREE.Vector4() },
  };
  // The court fades in once; the moving parts also fade across the loop seam.
  private readonly stageOpacity = { value: 0 };
  private readonly motionOpacity = { value: 0 };
  private readonly projScale = { value: 1 };
  private readonly bodyPositions: Float32Array;
  private readonly trailPositions = new Float32Array((TRAIL_SAMPLES + 1) * 3);
  private readonly trailSize = new Float32Array(TRAIL_SAMPLES + 1);
  private readonly body: THREE.Points;
  private readonly trail: THREE.Points;
  private readonly ripples: THREE.LineSegments[];
  private readonly bounces: SceneEvent[];
  private readonly shots: number[];
  private readonly disposables: { dispose(): void }[] = [];

  constructor(scene: RallyScene) {
    this.scene = scene;
    this.bodyStride = scene.playerCount * scene.pointsPerBody * 3;
    this.bounces = scene.events.filter((e) => e.kind === "bounce");
    this.shots = scene.events.filter((e) => e.kind === "shot").map((e) => e.frame);
    // Court frame is Z-up; three.js is Y-up.
    this.object.rotation.x = -Math.PI / 2;

    const court = segmentsGeometry([
      { segments: courtSegments(), alpha: 1 },
      { segments: netSegments().slice(0, 34), alpha: 0.9 },
      { segments: netSegments().slice(34), alpha: 0.28 },
    ]);
    this.add(new THREE.LineSegments(court, this.material(lineVertex, lineFragment, {
      uOpacity: this.stageOpacity,
      uColor: { value: vec3(PALETTE.mist) },
      uAlpha: { value: 0.3 },
    })));

    const path = new THREE.BufferGeometry();
    path.setAttribute("position", attribute(new Float32Array(scene.ball), 3));
    path.setAttribute("aAlpha", attribute(new Float32Array(scene.frameCount).fill(1), 1));
    this.add(new THREE.Line(path, this.material(lineVertex, lineFragment, {
      uOpacity: this.stageOpacity,
      uColor: { value: vec3(PALETTE.ball) },
      uAlpha: { value: 0.07 },
    })));

    const circle: number[] = [];
    for (let i = 0; i < RIPPLE_SEGMENTS; i++) {
      const a0 = (2 * Math.PI * i) / RIPPLE_SEGMENTS;
      const a1 = (2 * Math.PI * (i + 1)) / RIPPLE_SEGMENTS;
      circle.push(Math.cos(a0), Math.sin(a0), 0, Math.cos(a1), Math.sin(a1), 0);
    }
    const ring = new THREE.BufferGeometry();
    ring.setAttribute("position", new THREE.Float32BufferAttribute(circle, 3));
    ring.setAttribute("aAlpha", attribute(new Float32Array(circle.length / 3).fill(1), 1));
    this.disposables.push(ring);
    this.ripples = Array.from({ length: MAX_RIPPLES }, () => {
      const ripple = new THREE.LineSegments(ring, this.material(lineVertex, lineFragment, {
        uOpacity: this.motionOpacity,
        uColor: { value: vec3(PALETTE.ball) },
        uAlpha: { value: 0 },
      }));
      ripple.visible = false;
      return this.add(ripple, false);
    });

    const bodyCount = scene.playerCount * scene.pointsPerBody;
    this.bodyPositions = new Float32Array(this.bodyStride);
    const bodyGeometry = new THREE.BufferGeometry();
    bodyGeometry.setAttribute("position", attribute(this.bodyPositions, 3, true));
    bodyGeometry.setAttribute("aSize", attribute(new Float32Array(bodyCount).fill(1), 1));
    bodyGeometry.setAttribute("aAlpha", attribute(new Float32Array(bodyCount).fill(1), 1));
    this.body = this.add(new THREE.Points(bodyGeometry, this.material(pointVertex, bodyFragment, {
      uOpacity: this.motionOpacity,
      uPointSize: { value: 0.055 },
      uProjScale: this.projScale,
      uMist: { value: vec3(PALETTE.mist) },
      uIce: { value: vec3(PALETTE.ice) },
      uAlpha: { value: BODY_ALPHA },
    })));

    // Trail samples run from the tail (0) to the head (last); the head is the ball itself.
    const trailAlpha = new Float32Array(TRAIL_SAMPLES + 1);
    for (let i = 0; i < TRAIL_SAMPLES; i++) {
      const t = i / (TRAIL_SAMPLES - 1);
      this.trailSize[i] = 0.18 + 0.32 * t;
      trailAlpha[i] = 0.05 + 0.32 * t * t;
    }
    this.trailSize[TRAIL_SAMPLES] = 1;
    trailAlpha[TRAIL_SAMPLES] = 1;
    const trailGeometry = new THREE.BufferGeometry();
    trailGeometry.setAttribute("position", attribute(this.trailPositions, 3, true));
    trailGeometry.setAttribute("aSize", attribute(this.trailSize, 1, true));
    trailGeometry.setAttribute("aAlpha", attribute(trailAlpha, 1));
    this.trail = this.add(new THREE.Points(trailGeometry, this.material(pointVertex, ballFragment, {
      uOpacity: this.motionOpacity,
      uPointSize: { value: 0.62 },
      uProjScale: this.projScale,
      uBall: { value: vec3(PALETTE.ball) },
      uIce: { value: vec3(PALETTE.ice) },
    })));
  }

  update({ frame, intro, still, fade, resolution, camera }: RallyFrame): void {
    const { scene } = this;
    this.shared.uResolution.value.copy(resolution);
    this.shared.uFade.value.set(...fade);
    this.projScale.value = camera.projectionMatrix.elements[5] * resolution.y * 0.5;

    const last = scene.frameCount - 1;
    const f0 = Math.floor(frame);
    lerpInto(this.bodyPositions, 0, scene.bodies, f0, Math.min(f0 + 1, last), frame - f0, this.bodyStride);
    this.body.geometry.attributes.position.needsUpdate = true;

    for (let i = 0; i <= TRAIL_SAMPLES; i++) {
      const back = i === TRAIL_SAMPLES ? 0 : ((TRAIL_SAMPLES - 1 - i) / (TRAIL_SAMPLES - 1)) * TRAIL_FRAMES + 0.5;
      const sample = Math.max(frame - back, 0);
      const s0 = Math.floor(sample);
      lerpInto(this.trailPositions, i * 3, scene.ball, s0, Math.min(s0 + 1, last), sample - s0, 3);
    }
    const sinceShot = this.shots.reduce((best, s) => (frame >= s && frame - s < best ? frame - s : best), Infinity);
    this.trailSize[TRAIL_SAMPLES] = 1 + 0.9 * Math.exp(-sinceShot / 2.5);
    this.trail.geometry.attributes.position.needsUpdate = true;
    this.trail.geometry.attributes.aSize.needsUpdate = true;

    let used = 0;
    for (const bounce of this.bounces) {
      const age = frame - bounce.frame;
      if (age < 0 || age > RIPPLE_FRAMES || used >= MAX_RIPPLES) continue;
      const p = age / RIPPLE_FRAMES;
      const ripple = this.ripples[used++];
      ripple.visible = true;
      ripple.position.set(bounce.position_m[0], bounce.position_m[1], 0.01);
      ripple.scale.setScalar(0.12 + 1.15 * (1 - (1 - p) ** 3));
      (ripple.material as THREE.ShaderMaterial).uniforms.uAlpha.value = 0.75 * (1 - p) ** 2;
    }
    for (let i = used; i < MAX_RIPPLES; i++) this.ripples[i].visible = false;

    // Fade across the loop seam so bodies never jump back to the start.
    const envelope = still ? 1 : Math.max(0, Math.min(1, frame / LOOP_FADE_FRAMES, (last - frame) / LOOP_FADE_FRAMES));
    const eased = intro * intro * (3 - 2 * intro);
    this.stageOpacity.value = eased;
    this.motionOpacity.value = envelope * eased;
  }

  dispose(): void {
    for (const item of this.disposables) item.dispose();
  }

  private material(vertexShader: string, fragmentShader: string, own: Uniforms) {
    const material = new THREE.ShaderMaterial({
      vertexShader,
      fragmentShader,
      uniforms: { ...this.shared, ...own },
      transparent: true,
      depthWrite: false,
      depthTest: false,
      blending: THREE.AdditiveBlending,
    });
    this.disposables.push(material);
    return material;
  }

  private add<T extends THREE.Line | THREE.Points>(object: T, ownsGeometry = true): T {
    object.frustumCulled = false;
    if (ownsGeometry) this.disposables.push(object.geometry);
    this.object.add(object);
    return object;
  }
}
