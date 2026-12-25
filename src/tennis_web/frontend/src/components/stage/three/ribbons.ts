import * as THREE from "three";

import type { Vec3 } from "@/lib/stage/camera";

/** One line of the stage: at least two points in the court frame. */
export interface Ribbon {
  id: string;
  points: readonly Vec3[];
  color: string;
  /** How bright the line is among the others, 0 to 1. */
  strength?: number;
}

const VERTEX = /* glsl */ `
  attribute vec3 before;
  attribute vec3 after;
  attribute vec3 tint;
  attribute vec4 place; // side of the line, share of its length, index of the line, its strength
  uniform vec2 uResolution;
  uniform float uWidth, uFocus, uFlat;
  varying vec3 vTint;
  varying vec4 vPlace;
  vec4 project(vec3 p) { return projectionMatrix * modelViewMatrix * vec4(p.xy, mix(p.z, 0.012, uFlat), 1.0); }
  void main() {
    vTint = tint;
    vPlace = place;
    vec4 here = project(position);
    vec4 a = project(before);
    vec4 b = project(after);
    vec2 along = (b.xy / b.w - a.xy / a.w) * uResolution;
    vec2 dir = length(along) > 1e-4 ? normalize(along) : vec2(1.0, 0.0);
    float width = uWidth * (place.z == uFocus ? 2.0 : 1.0);
    here.xy += vec2(-dir.y, dir.x) * place.x * width / uResolution * here.w;
    gl_Position = here;
  }
`;

const FRAGMENT = /* glsl */ `
  uniform float uOpacity, uFocus, uReveal, uTail, uFlat, uGlow;
  varying vec3 vTint;
  varying vec4 vPlace;
  void main() {
    if (vPlace.y > uReveal) discard;
    float across = 1.0 - abs(vPlace.x);
    float edge = mix(smoothstep(0.0, 0.55, across), across * across, uGlow);
    // A line starts thin in light and ends bright, so its direction shows without an arrow.
    float tail = mix(1.0, 0.12 + 0.88 * smoothstep(0.0, 0.85, vPlace.y), uTail);
    float dim = uFocus < 0.0 ? vPlace.w : (vPlace.z == uFocus ? 1.35 : 0.14 * vPlace.w);
    float alpha = clamp(uOpacity * edge * tail * dim, 0.0, 1.0);
    if (alpha < 0.004) discard;
    gl_FragColor = vec4(mix(vTint, vec3(0.0), uFlat), alpha);
    #include <colorspace_fragment>
  }
`;

export interface RibbonLook {
  /** Pixels, before the device's pixel ratio. */
  width: number;
  opacity: number;
  /** How much a line fades towards its start, 0 to 1. */
  tail: number;
  /** Draws the lines on the ground in black, as their shadows. */
  shadow?: boolean;
  /** Draws a wide soft light around the lines instead of the lines. */
  glow?: boolean;
}

/** Lines of constant width on the screen with soft edges, all in one draw call. */
export class Ribbons {
  readonly mesh: THREE.Mesh<THREE.BufferGeometry, THREE.ShaderMaterial>;

  constructor(geometry: THREE.BufferGeometry, look: RibbonLook) {
    const material = new THREE.ShaderMaterial({
      vertexShader: VERTEX,
      fragmentShader: FRAGMENT,
      transparent: true,
      depthWrite: false,
      side: THREE.DoubleSide,
      blending: look.glow ? THREE.AdditiveBlending : THREE.NormalBlending,
      uniforms: {
        uResolution: { value: new THREE.Vector2(1, 1) }, uWidth: { value: look.width }, uOpacity: { value: look.opacity },
        uTail: { value: look.tail }, uFocus: { value: -1 }, uReveal: { value: 1 }, uFlat: { value: look.shadow ? 1 : 0 }, uGlow: { value: look.glow ? 1 : 0 },
      },
    });
    this.mesh = new THREE.Mesh(geometry, material);
    // The vertices move in the shader, so the box of the geometry is only the box of the lines.
    this.mesh.frustumCulled = false;
    this.mesh.renderOrder = look.shadow ? 1 : look.glow ? 2 : 3;
  }

  /** The canvas size in CSS pixels; widths are in the same unit. */
  setResolution(width: number, height: number) {
    this.mesh.material.uniforms.uResolution.value.set(width, height);
  }

  /** The line drawn in full while the others fade, or -1. */
  setFocus(index: number) {
    this.mesh.material.uniforms.uFocus.value = index;
  }

  /** The drawn share of every line, from its start. */
  setReveal(share: number) {
    this.mesh.material.uniforms.uReveal.value = share;
  }

  setOpacity(opacity: number) {
    this.mesh.material.uniforms.uOpacity.value = opacity;
  }

  dispose() {
    this.mesh.material.dispose();
  }
}

const CHANNELS = ["position", "before", "after", "tint", "place"] as const;
const SIZE = { position: 3, before: 3, after: 3, tint: 3, place: 4 } as const;

function allocate(points: number): THREE.BufferGeometry {
  const geometry = new THREE.BufferGeometry();
  for (const name of CHANNELS) geometry.setAttribute(name, new THREE.BufferAttribute(new Float32Array(points * 2 * SIZE[name]), SIZE[name]));
  return geometry;
}

/** Writes one line at `at` (in points); returns the next free point. */
function writeLine(geometry: THREE.BufferGeometry, at: number, points: readonly Vec3[], color: THREE.Color, line: number, strength = 1): number {
  const lengths = [0];
  for (let i = 1; i < points.length; i++) {
    const [a, b] = [points[i - 1], points[i]];
    lengths.push(lengths[i - 1] + Math.hypot(b[0] - a[0], b[1] - a[1], b[2] - a[2]));
  }
  const whole = lengths[lengths.length - 1] || 1;
  const [position, before, after, tint, place] = CHANNELS.map((name) => geometry.getAttribute(name) as THREE.BufferAttribute);
  points.forEach((point, i) => {
    const previous = points[Math.max(0, i - 1)];
    const next = points[Math.min(points.length - 1, i + 1)];
    for (const side of [0, 1]) {
      const vertex = (at + i) * 2 + side;
      position.setXYZ(vertex, ...point);
      before.setXYZ(vertex, ...previous);
      after.setXYZ(vertex, ...next);
      tint.setXYZ(vertex, color.r, color.g, color.b);
      place.setXYZW(vertex, side === 0 ? -1 : 1, lengths[i] / whole, line, strength);
    }
  });
  return at + points.length;
}

function stripIndex(lengths: readonly number[]): number[] {
  const index: number[] = [];
  let at = 0;
  for (const length of lengths) {
    for (let i = 0; i + 1 < length; i++) {
      const v = (at + i) * 2;
      index.push(v, v + 1, v + 2, v + 2, v + 1, v + 3);
    }
    at += length;
  }
  return index;
}

/** The shared geometry of a set of lines; `line` in the shader is the index in `ribbons`. */
export function ribbonGeometry(ribbons: readonly Ribbon[]): THREE.BufferGeometry {
  const short = ribbons.find(({ points }) => points.length < 2);
  if (short) throw new Error(`The line ${short.id} has fewer than two points.`);
  const geometry = allocate(ribbons.reduce((sum, { points }) => sum + points.length, 0));
  let at = 0;
  ribbons.forEach(({ points, color, strength }, line) => {
    at = writeLine(geometry, at, points, new THREE.Color(color), line, strength);
  });
  geometry.setIndex(stripIndex(ribbons.map(({ points }) => points.length)));
  return geometry;
}

/** A line that is rewritten every frame, for the ball's trail. */
export class Trail {
  readonly ribbons: Ribbons;
  private readonly geometry: THREE.BufferGeometry;

  constructor(private readonly capacity: number, private readonly color: THREE.Color, look: RibbonLook) {
    this.geometry = allocate(capacity);
    this.geometry.setIndex(stripIndex([capacity]));
    this.geometry.setDrawRange(0, 0);
    this.ribbons = new Ribbons(this.geometry, look);
  }

  update(points: readonly Vec3[]) {
    const drawn = points.slice(-this.capacity);
    this.geometry.setDrawRange(0, Math.max(0, drawn.length - 1) * 6);
    if (drawn.length < 2) return;
    writeLine(this.geometry, 0, drawn, this.color, 0);
    for (const name of CHANNELS) (this.geometry.getAttribute(name) as THREE.BufferAttribute).needsUpdate = true;
  }

  dispose() {
    this.geometry.dispose();
    this.ribbons.dispose();
  }
}

/** The line nearest to a point of the canvas (CSS pixels), within `reach` pixels; -1 for none. */
export function nearestRibbon(
  ribbons: readonly Ribbon[], toScreen: THREE.Matrix4, size: { width: number; height: number }, pointer: { x: number; y: number }, reach: number,
): number {
  const clip = new THREE.Vector4();
  let best = -1;
  let nearest = reach;
  ribbons.forEach(({ points }, index) => {
    let previous: { x: number; y: number } | null = null;
    for (const [x, y, z] of points) {
      clip.set(x, y, z, 1).applyMatrix4(toScreen);
      if (clip.w <= 0) {
        previous = null;
        continue;
      }
      const here = { x: ((clip.x / clip.w + 1) / 2) * size.width, y: ((1 - clip.y / clip.w) / 2) * size.height };
      const from = previous ?? here;
      const [dx, dy] = [here.x - from.x, here.y - from.y];
      const span = dx * dx + dy * dy;
      const t = span === 0 ? 0 : Math.min(1, Math.max(0, ((pointer.x - from.x) * dx + (pointer.y - from.y) * dy) / span));
      const distance = Math.hypot(pointer.x - from.x - dx * t, pointer.y - from.y - dy * t);
      if (distance < nearest) [nearest, best] = [distance, index];
      previous = here;
    }
  });
  return best;
}
