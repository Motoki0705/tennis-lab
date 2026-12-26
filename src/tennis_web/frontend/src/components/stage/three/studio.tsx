"use client";

import { useEffect, useMemo } from "react";
import * as THREE from "three";

import { NET_ARROW_M } from "@/lib/stage/form-scene";
import { STAGE } from "@/lib/stage/palette";

const REACH = 5;

/** A dark floor with a ring every half metre from the hips, lost in the dark towards its edge. */
function floorMaterial(): THREE.MeshLambertMaterial {
  const material = new THREE.MeshLambertMaterial({ dithering: true });
  const uniforms = {
    uFloor: { value: new THREE.Color(STAGE.studio) }, uLine: { value: new THREE.Color(STAGE.line) }, uDark: { value: new THREE.Color(STAGE.background) },
  };
  material.onBeforeCompile = (shader) => {
    Object.assign(shader.uniforms, uniforms);
    shader.vertexShader = shader.vertexShader
      .replace("#include <common>", "#include <common>\nvarying vec2 vGround;")
      .replace("#include <begin_vertex>", "#include <begin_vertex>\nvGround = position.xy;");
    shader.fragmentShader = shader.fragmentShader
      .replace("#include <common>", "#include <common>\nvarying vec2 vGround;\nuniform vec3 uFloor, uLine, uDark;")
      .replace("#include <color_fragment>", "#include <color_fragment>\ndiffuseColor.rgb = uFloor;")
      .replace("#include <opaque_fragment>", /* glsl */ `
        float r = length(vGround);
        float w = max(fwidth(r), 1e-4);
        float ring = 1.0 - smoothstep(w * 0.4, w * 1.5, abs(fract(r / 0.5 - 0.5) - 0.5) * 0.5);
        float whole = 1.0 - smoothstep(w * 0.4, w * 1.5, abs(fract(r - 0.5) - 0.5));
        outgoingLight += uLine * (0.05 * ring + 0.07 * whole) * step(0.25, r);
        outgoingLight = mix(outgoingLight, uDark, smoothstep(0.9, 3.6, r));
        #include <opaque_fragment>`);
  };
  return material;
}

/** Three chevrons on the floor that point to the net. */
function chevrons(): THREE.BufferGeometry {
  const [half, depth, width] = [0.11, 0.09, 0.035];
  const positions = [NET_ARROW_M - 0.4, NET_ARROW_M - 0.25, NET_ARROW_M - 0.1].flatMap((y) => [-1, 1].flatMap((side) => {
    const [a, b] = [[side * half, y - depth], [0, y]];
    return [a, b, [b[0], b[1] - width * 1.6], a, [b[0], b[1] - width * 1.6], [a[0], a[1] - width * 1.6]].flatMap(([px, py]) => [px, py, 0.008]);
  }));
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
  return geometry;
}

/** The empty room a swing is looked at in: a floor to read distances from, and the way to the net. */
export function Studio() {
  const parts = useMemo(() => ({ floor: floorMaterial(), chevrons: chevrons() }), []);
  useEffect(() => () => Object.values(parts).forEach((part) => part.dispose()), [parts]);
  return (
    <group name="studio">
      <mesh material={parts.floor} receiveShadow renderOrder={-3}>
        <circleGeometry args={[REACH, 72]} />
      </mesh>
      <mesh geometry={parts.chevrons} renderOrder={-1}>
        <meshBasicMaterial color={STAGE.line} transparent opacity={0.55} depthWrite={false} side={THREE.DoubleSide} />
      </mesh>
    </group>
  );
}
