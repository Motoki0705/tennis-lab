import * as THREE from "three";

import type { Vec3 } from "@/lib/stage/camera";

const VERTEX = /* glsl */ `
  attribute float strength;
  uniform float uSize, uDpr;
  varying float vStrength;
  void main() {
    vStrength = strength;
    gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
    gl_PointSize = uSize * uDpr;
  }
`;
const FRAGMENT = /* glsl */ `
  uniform vec3 uColor;
  uniform float uOpacity, uHollow, uSize, uDpr;
  varying float vStrength;
  void main() {
    float r = length(gl_PointCoord - 0.5) * 2.0;
    float px = 2.0 / (uSize * uDpr);
    float disc = 1.0 - smoothstep(1.0 - 2.0 * px, 1.0, r);
    float hole = smoothstep(1.0 - uHollow - px, 1.0 - uHollow + px, r);
    float alpha = disc * (uHollow > 0.0 ? hole : 1.0) * uOpacity * vStrength;
    if (alpha < 0.004) discard;
    gl_FragColor = vec4(uColor, alpha);
    #include <colorspace_fragment>
  }
`;

/** Round marks of a constant size on the screen: filled, or a ring. */
export class Dots {
  readonly points: THREE.Points<THREE.BufferGeometry, THREE.ShaderMaterial>;

  constructor(look: { color: string; size: number; opacity: number; /** Width of the ring as a share of the radius; 0 is a filled disc. */ hollow: number; order: number }) {
    const material = new THREE.ShaderMaterial({
      vertexShader: VERTEX, fragmentShader: FRAGMENT, transparent: true, depthWrite: false, depthTest: false,
      uniforms: {
        uColor: { value: new THREE.Color(look.color) }, uSize: { value: look.size }, uDpr: { value: 1 }, uOpacity: { value: look.opacity }, uHollow: { value: look.hollow },
      },
    });
    this.points = new THREE.Points(new THREE.BufferGeometry(), material);
    this.points.frustumCulled = false;
    this.points.renderOrder = look.order;
  }

  setPoints(points: readonly Vec3[], strengths?: readonly number[]) {
    const geometry = this.points.geometry;
    geometry.setAttribute("position", new THREE.Float32BufferAttribute(points.flat(), 3));
    geometry.setAttribute("strength", new THREE.Float32BufferAttribute(points.map((_, i) => strengths?.[i] ?? 1), 1));
    this.points.visible = points.length > 0;
  }

  setPixelRatio(dpr: number) {
    this.points.material.uniforms.uDpr.value = dpr;
  }

  setOpacity(opacity: number) {
    this.points.material.uniforms.uOpacity.value = opacity;
  }

  dispose() {
    this.points.geometry.dispose();
    this.points.material.dispose();
  }
}
