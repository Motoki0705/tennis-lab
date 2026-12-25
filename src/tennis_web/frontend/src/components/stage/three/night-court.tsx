"use client";

import { useEffect, useMemo } from "react";
import * as THREE from "three";

import { COURT } from "@/lib/court/geometry";
import { COURT_LINES, NET } from "@/lib/stage/coords";
import { STAGE } from "@/lib/stage/palette";

/** The court lines as flat quads just above the ground. */
function lineGeometry(): THREE.BufferGeometry {
  const positions = COURT_LINES.flatMap(({ from: [x0, y0], to: [x1, y1], width }) => {
    const h = width / 2;
    const [ax, ay, bx, by] = [Math.min(x0, x1) - h, Math.min(y0, y1) - h, Math.max(x0, x1) + h, Math.max(y0, y1) + h];
    return [ax, ay, bx, ay, bx, by, ax, ay, bx, by, ax, by].flatMap((value, i) => (i % 2 ? [value, 0.004] : [value]));
  });
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
  geometry.setAttribute("normal", new THREE.Float32BufferAttribute(positions.map((_, i) => (i % 3 === 2 ? 1 : 0)), 3));
  return geometry;
}

/** The ground: the court, its run-off and a soft end in the dark, with the players' shadows on it. */
function groundMaterial(): THREE.MeshLambertMaterial {
  const material = new THREE.MeshLambertMaterial({ dithering: true });
  const uniforms = {
    uCourt: { value: new THREE.Color(STAGE.court) },
    uRunOff: { value: new THREE.Color(STAGE.runOff) },
    uDark: { value: new THREE.Color(STAGE.background) },
    uHalf: { value: new THREE.Vector2(COURT.doublesHalfWidth, COURT.halfLength) },
  };
  material.onBeforeCompile = (shader) => {
    Object.assign(shader.uniforms, uniforms);
    shader.vertexShader = shader.vertexShader
      .replace("#include <common>", "#include <common>\nvarying vec2 vGround;")
      .replace("#include <begin_vertex>", "#include <begin_vertex>\nvGround = position.xy;");
    shader.fragmentShader = shader.fragmentShader
      .replace("#include <common>", "#include <common>\nvarying vec2 vGround;\nuniform vec3 uCourt, uRunOff, uDark;\nuniform vec2 uHalf;")
      .replace("#include <color_fragment>", /* glsl */ `#include <color_fragment>
        vec2 over = abs(vGround) - uHalf;
        float outside = max(over.x, over.y);
        float w = max(fwidth(outside), 1e-4);
        diffuseColor.rgb = mix(uCourt, uRunOff, smoothstep(-w, w, outside));
        // The floodlights reach the middle of the court best.
        diffuseColor.rgb *= 0.74 + 0.42 * exp(-dot(vGround * vec2(0.09, 0.05), vGround * vec2(0.09, 0.05)));`)
      .replace("#include <opaque_fragment>", /* glsl */ `
        float away = length(max(over + 0.5, 0.0));
        outgoingLight = mix(outgoingLight, uDark, smoothstep(1.2, 7.5, away));
        #include <opaque_fragment>`);
  };
  return material;
}

export function netMaterial(): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    transparent: true, depthWrite: false, side: THREE.DoubleSide,
    uniforms: { uColor: { value: new THREE.Color(STAGE.net) } },
    vertexShader: "varying vec2 vAt; void main() { vAt = position.xy; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }",
    fragmentShader: /* glsl */ `
      varying vec2 vAt; uniform vec3 uColor;
      void main() {
        vec2 cell = vAt / 0.09;
        vec2 w = fwidth(cell);
        vec2 to = abs(fract(cell - 0.5) - 0.5);
        vec2 cord = (1.0 - smoothstep(w * 0.4, w * 1.4 + 0.05, to)) * clamp(0.75 / max(w * 3.0, 0.75), 0.0, 1.0);
        gl_FragColor = vec4(uColor, 0.07 + 0.3 * max(cord.x, cord.y));
        #include <colorspace_fragment>
      }`,
  });
}

const GROUND_REACH = 12;

/** The court under floodlights, in court metres; it fades into the page. */
export function NightCourt() {
  const parts = useMemo(() => ({ lines: lineGeometry(), ground: groundMaterial(), net: netMaterial() }), []);
  useEffect(() => () => Object.values(parts).forEach((part) => part.dispose()), [parts]);
  return (
    <group name="court">
      <mesh material={parts.ground} receiveShadow renderOrder={-3}>
        <planeGeometry args={[2 * (COURT.doublesHalfWidth + GROUND_REACH), 2 * (COURT.halfLength + GROUND_REACH)]} />
      </mesh>
      <mesh geometry={parts.lines} receiveShadow renderOrder={-2}>
        <meshLambertMaterial color={STAGE.line} emissive={STAGE.line} emissiveIntensity={0.16} polygonOffset polygonOffsetFactor={-2} polygonOffsetUnits={-2} />
      </mesh>
      <group name="net">
        <mesh material={parts.net} position={[0, 0, NET.heightM / 2]} rotation={[Math.PI / 2, 0, 0]} renderOrder={2}>
          <planeGeometry args={[2 * NET.halfWidthM, NET.heightM]} />
        </mesh>
        <mesh position={[0, 0, NET.heightM - 0.035]} castShadow>
          <boxGeometry args={[2 * NET.halfWidthM, 0.03, 0.07]} />
          <meshLambertMaterial color={STAGE.line} emissive={STAGE.line} emissiveIntensity={0.2} />
        </mesh>
        {[-NET.halfWidthM, NET.halfWidthM].map((x) => (
          <mesh key={x} position={[x, 0, (NET.heightM + 0.05) / 2]} rotation={[Math.PI / 2, 0, 0]} castShadow>
            <cylinderGeometry args={[0.045, 0.045, NET.heightM + 0.05, 14]} />
            <meshLambertMaterial color="#5d7074" />
          </mesh>
        ))}
      </group>
    </group>
  );
}

/** Half of the ground whose shadows are drawn, in metres: the smaller it is, the sharper they are. */
export const COURT_REACH = [12, 18] as const;
export const STUDIO_REACH = [3, 3] as const;

/** Two floodlight banks: one casts the shadows, the sky fills them. */
export function NightLights({ reach: [x, y] }: { reach: readonly [number, number] }) {
  return (
    <>
      <hemisphereLight args={["#e6f2ff", "#16302c", 1.25]} />
      <directionalLight
        position={[8, 15, 7]} intensity={2.3} castShadow shadow-mapSize={[2048, 2048]} shadow-bias={-0.0006} shadow-normalBias={0.02}
        shadow-camera-left={-x} shadow-camera-right={x} shadow-camera-top={y} shadow-camera-bottom={-y} shadow-camera-near={1} shadow-camera-far={45}
      />
      <directionalLight position={[-9, 11, -12]} intensity={0.7} color="#bfe3ff" />
    </>
  );
}
