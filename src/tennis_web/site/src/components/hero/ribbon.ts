import * as THREE from "three";

import { PALETTE } from "./palette";

const LINES = 64;
const SAMPLES = 280;

const vertexShader = /* glsl */ `
uniform float uTime;
uniform float uLength;
uniform float uWidth;
attribute vec2 aUV;
varying float vEdge;
varying float vGlance;
varying float vAcross;

vec3 ribbon(float u, float v, float t) {
  float s = (u - 0.5) * uLength;
  vec3 c = vec3(
    s,
    0.95 * sin(s * 0.38 + t * 0.50) + 0.42 * sin(s * 0.91 - t * 0.33 + 1.7),
    1.30 * cos(s * 0.27 + t * 0.26) + 0.35 * sin(s * 0.63 + t * 0.41)
  );
  float twist = s * 0.30 + t * 0.19 + 1.1 * sin(s * 0.16 - t * 0.12);
  float width = uWidth * (0.72 + 0.28 * sin(s * 0.33 + t * 0.37 + 0.6));
  vec3 across = vec3(0.0, cos(twist), sin(twist));
  // A faint ripple per line keeps the surface from looking extruded.
  float shimmer = 0.045 * sin(v * 9.0 + s * 1.3 - t * 0.9);
  return c + across * (v * width + shimmer);
}

void main() {
  vec3 p = ribbon(aUV.x, aUV.y, uTime);
  vec3 du = ribbon(aUV.x + 0.003, aUV.y, uTime) - p;
  vec3 dv = ribbon(aUV.x, aUV.y + 0.03, uTime) - p;
  vec3 normal = normalize(normalMatrix * normalize(cross(du, dv)));
  vec4 mv = modelViewMatrix * vec4(p, 1.0);
  vec3 toEye = normalize(-mv.xyz);
  // Where the surface turns edge-on the lines bunch up; brighten them like silk.
  vGlance = pow(1.0 - abs(dot(normal, toEye)), 1.6);
  // smoothstep needs edge0 < edge1 (GLSL ES leaves the reverse undefined), so fall-offs invert it.
  vEdge = smoothstep(0.0, 0.18, aUV.x) * (1.0 - smoothstep(0.8, 1.0, aUV.x));
  vAcross = aUV.y;
  gl_Position = projectionMatrix * mv;
}
`;

const fragmentShader = /* glsl */ `
uniform vec3 uDeep;
uniform vec3 uMist;
uniform vec3 uIce;
uniform float uOpacity;
uniform vec2 uResolution;
uniform vec4 uFade;
varying float vEdge;
varying float vGlance;
varying float vAcross;

void main() {
  vec2 q = gl_FragCoord.xy / uResolution;
  float fade = smoothstep(uFade.z, uFade.w, dot(q, uFade.xy));
  vec3 color = mix(uDeep, uMist, smoothstep(0.0, 0.6, vGlance));
  color = mix(color, uIce, smoothstep(0.55, 1.0, vGlance));
  float rim = 0.7 + 0.3 * smoothstep(0.75, 1.0, abs(vAcross));
  float alpha = vEdge * fade * uOpacity * rim * (0.16 + 0.84 * vGlance);
  gl_FragColor = vec4(color, alpha);
}
`;

function ribbonGeometry(): THREE.BufferGeometry {
  const uv = new Float32Array(LINES * SAMPLES * 2);
  const index: number[] = [];
  for (let line = 0; line < LINES; line++) {
    const v = (line / (LINES - 1)) * 2 - 1;
    for (let i = 0; i < SAMPLES; i++) {
      const k = line * SAMPLES + i;
      uv[k * 2] = i / (SAMPLES - 1);
      uv[k * 2 + 1] = v;
      if (i > 0) index.push(k - 1, k);
    }
  }
  const geometry = new THREE.BufferGeometry();
  // Positions are computed in the shader; this attribute only sizes the draw.
  geometry.setAttribute("position", new THREE.BufferAttribute(new Float32Array(LINES * SAMPLES * 3), 3));
  geometry.setAttribute("aUV", new THREE.BufferAttribute(uv, 2));
  geometry.setIndex(index);
  return geometry;
}

/**
 * The geometric half: a twisting ribbon of fine lines whose shape is computed
 * on the GPU from time, so it flows without per-frame CPU work.
 */
export class WaveRibbon {
  readonly object: THREE.LineSegments;
  private readonly material: THREE.ShaderMaterial;

  constructor() {
    this.material = new THREE.ShaderMaterial({
      vertexShader,
      fragmentShader,
      uniforms: {
        uTime: { value: 0 },
        uLength: { value: 18 },
        uWidth: { value: 2.3 },
        uDeep: { value: new THREE.Vector3(...PALETTE.deep) },
        uMist: { value: new THREE.Vector3(...PALETTE.mist) },
        uIce: { value: new THREE.Vector3(...PALETTE.ice) },
        uOpacity: { value: 0.9 },
        uResolution: { value: new THREE.Vector2(1, 1) },
        uFade: { value: new THREE.Vector4() },
      },
      transparent: true,
      depthWrite: false,
      depthTest: false,
      blending: THREE.AdditiveBlending,
    });
    this.object = new THREE.LineSegments(ribbonGeometry(), this.material);
    this.object.frustumCulled = false;
    this.object.rotation.set(0.2, -0.38, 0.62);
  }

  update(time: number, fade: readonly [number, number, number, number], resolution: THREE.Vector2): void {
    const uniforms = this.material.uniforms;
    uniforms.uTime.value = time;
    uniforms.uResolution.value.copy(resolution);
    uniforms.uFade.value.set(...fade);
  }

  dispose(): void {
    this.object.geometry.dispose();
    this.material.dispose();
  }
}
