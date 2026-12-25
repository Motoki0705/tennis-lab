import * as THREE from "three";

import { BODY_JOINTS } from "@/lib/motion/block";
import type { BodyRig, OutfitCuts, PlayerBones, SampledPose } from "@/lib/motion/rig";
import type { Outfit } from "@/lib/stage/cast";

/** Ghosts are drawn after the marks on the floor. */
const GHOST_ORDER = 6;

const PARTS = ["shirt", "shorts", "skin", "socks", "shoes", "hair"] as const;

/**
 * Which part of the outfit a point of the body wears, from its place on the
 * rest pose (arms stretched sideways, metres; the cuts come with the rig):
 * cut lines stay sharp at any distance and move with the body.
 */
function outfitShader(cuts: OutfitCuts): string {
  const at = (value: number) => value.toFixed(4);
  return /* glsl */ `
  uniform vec3 uShirt, uShorts, uSkin, uSocks, uShoes, uHair;
  uniform float uRim, uGhost;
  uniform vec3 uRimColor;
  varying vec3 vRest;
  float above(float d) { float w = max(fwidth(d), 1e-5); return smoothstep(-w, w, d); }
  vec3 outfit(vec3 p) {
    float across = abs(p.x);
    vec3 c = uSkin;
    c = mix(c, uShorts, (1.0 - above(p.y - (${at(cuts.hem)}))) * above(p.y - (${at(cuts.shorts)})));
    c = mix(c, uSocks, 1.0 - above(p.y - (${at(cuts.socks)})));
    c = mix(c, uShoes, 1.0 - above(p.y - (${at(cuts.shoes)}) + 0.25 * max(p.z, 0.0)));
    c = mix(c, uSocks, 1.0 - above(p.y - (${at(cuts.sole)}) - (${at(cuts.pitch)}) * p.z));
    // The collar dips at the front and rises along the shoulders.
    float collar = ${at(cuts.collar)} + 1.3 * max(across - 0.055, 0.0) - 0.3 * max(p.z, 0.0);
    c = mix(c, uShirt, above(p.y - (${at(cuts.hem)})) * (1.0 - above(p.y - collar)) * (1.0 - above(across - ${at(cuts.sleeve)})));
    // The hairline is higher over the forehead than at the nape.
    c = mix(c, uHair, above(p.y - (${at(cuts.hair)}) - 0.75 * p.z));
    return c;
  }
`;
}

export interface FigureLook {
  outfit: Outfit;
  /** Strength and colour of the light edge that lifts the figure off the dark court. */
  rim: number;
  rimColor: string;
  /** See-through with a bright edge and without a shadow, for a figure laid over another one. */
  ghost: boolean;
}

function figureMaterial(cuts: OutfitCuts): { material: THREE.MeshStandardMaterial; uniforms: Record<string, THREE.IUniform> } {
  const uniforms: Record<string, THREE.IUniform> = {
    ...Object.fromEntries(PARTS.map((part) => [`u${part[0].toUpperCase()}${part.slice(1)}`, { value: new THREE.Color() }])),
    uRim: { value: 0 },
    uGhost: { value: 0 },
    uRimColor: { value: new THREE.Color() },
  };
  const material = new THREE.MeshStandardMaterial({ roughness: 0.82, metalness: 0 });
  material.onBeforeCompile = (shader) => {
    Object.assign(shader.uniforms, uniforms);
    shader.vertexShader = shader.vertexShader
      .replace("#include <common>", "#include <common>\nvarying vec3 vRest;")
      .replace("#include <begin_vertex>", "#include <begin_vertex>\nvRest = position;");
    shader.fragmentShader = shader.fragmentShader
      .replace("#include <common>", `#include <common>\n${outfitShader(cuts)}`)
      .replace("#include <color_fragment>", "#include <color_fragment>\ndiffuseColor.rgb = outfit(vRest);")
      .replace(
        "#include <opaque_fragment>",
        `float rim = pow(1.0 - saturate(dot(normalize(normal), normalize(vViewPosition))), mix(2.6, 2.1, uGhost));
        outgoingLight = mix(outgoingLight + uRimColor * (rim * uRim), uRimColor * (0.5 + 0.7 * rim), uGhost);
        diffuseColor.a *= mix(1.0, 0.1 + 0.85 * rim, uGhost);
        #include <opaque_fragment>`,
      );
  };
  // Every figure shares one program; its colours are uniforms.
  material.customProgramCacheKey = () => "tennis-figure";
  return { material, uniforms };
}

/** The mesh data every figure shares. */
export function figureGeometry(rig: BodyRig): THREE.BufferGeometry {
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.BufferAttribute(rig.positions, 3));
  geometry.setAttribute("skinIndex", new THREE.BufferAttribute(rig.skinIndices, 4));
  geometry.setAttribute("skinWeight", new THREE.BufferAttribute(rig.skinWeights, 4, true));
  geometry.setIndex(new THREE.BufferAttribute(rig.indices, 1));
  geometry.computeVertexNormals();
  return geometry;
}

/**
 * One posed figure in the court frame (metres, z up). The stored pelvis
 * rotation turns the rig's frame (+y up, +z forward) into the court, so the
 * bones need no other change of axes.
 */
export class Figure {
  readonly object = new THREE.Group();
  private readonly mesh: THREE.SkinnedMesh;
  /** Writes the depth of a ghost before its colours, so that only its near side shows. */
  private veil: THREE.SkinnedMesh | null = null;
  private worn: FigureLook | null = null;
  private readonly bones: THREE.Bone[];
  private readonly uniforms: Record<string, THREE.IUniform>;
  private readonly pelvisOffset = new THREE.Vector3();
  private readonly offset = new THREE.Vector3();

  constructor(private readonly rig: BodyRig, private readonly geometry: THREE.BufferGeometry) {
    this.bones = rig.joints.map(() => new THREE.Bone());
    rig.parents.forEach((parent, joint) => {
      if (parent >= 0) this.bones[parent].add(this.bones[joint]);
    });
    const inverses = rig.joints.map(([x, y, z]) => new THREE.Matrix4().makeTranslation(-x, -y, -z));
    const { material, uniforms } = figureMaterial(rig.outfit);
    this.uniforms = uniforms;
    this.mesh = new THREE.SkinnedMesh(geometry, material);
    this.mesh.add(this.bones[0]);
    this.mesh.bind(new THREE.Skeleton(this.bones, inverses), new THREE.Matrix4());
    // The bounds of a skinned mesh follow its rest pose at the origin; the players are always near the view.
    this.mesh.frustumCulled = false;
    this.object.add(this.mesh);
    this.object.visible = false;
  }

  setBones({ scale, jointOffsets }: PlayerBones) {
    if (jointOffsets.length !== BODY_JOINTS) throw new Error(`A body needs ${BODY_JOINTS} joint offsets.`);
    this.bones[0].scale.setScalar(scale);
    for (let joint = 1; joint < BODY_JOINTS; joint++) {
      const [x, y, z] = jointOffsets[joint];
      this.bones[joint].position.set(x / scale, y / scale, z / scale);
    }
    this.pelvisOffset.set(...this.rig.pelvisOffset).multiplyScalar(scale);
  }

  /** Cheap to call every frame: a look that is already worn changes nothing. */
  setLook(look: FigureLook) {
    if (look === this.worn) return;
    this.worn = look;
    const { outfit, rim, rimColor, ghost } = look;
    for (const part of PARTS) (this.uniforms[`u${part[0].toUpperCase()}${part.slice(1)}`].value as THREE.Color).set(outfit[part]);
    this.uniforms.uRim.value = rim;
    (this.uniforms.uRimColor.value as THREE.Color).set(rimColor);
    this.uniforms.uGhost.value = Number(ghost);
    const material = this.mesh.material as THREE.MeshStandardMaterial;
    if (material.transparent !== ghost) material.needsUpdate = true;
    material.transparent = ghost;
    material.depthWrite = !ghost;
    this.mesh.castShadow = !ghost;
    this.mesh.renderOrder = ghost ? GHOST_ORDER + 1 : 0;
    if (ghost && this.veil === null) {
      const { material: depth } = figureMaterial(this.rig.outfit);
      depth.colorWrite = false;
      depth.transparent = true;
      this.veil = new THREE.SkinnedMesh(this.geometry, depth);
      this.veil.bind(this.mesh.skeleton, new THREE.Matrix4());
      this.veil.frustumCulled = false;
      this.veil.renderOrder = GHOST_ORDER;
      this.object.add(this.veil);
    }
    if (this.veil) this.veil.visible = ghost;
  }

  /** Shows the figure in a pose, or hides it where the body was not placed. */
  setPose(pose: SampledPose | null) {
    this.object.visible = pose !== null;
    if (pose === null) return;
    this.bones.forEach((bone, joint) => bone.quaternion.fromArray(pose.joints, joint * 4));
    const pelvis = this.bones[0];
    this.offset.copy(this.pelvisOffset).applyQuaternion(pelvis.quaternion);
    pelvis.position.set(pose.root[0], pose.root[1], pose.root[2]).add(this.offset);
  }

  dispose() {
    this.mesh.skeleton.dispose();
    (this.mesh.material as THREE.Material).dispose();
    (this.veil?.material as THREE.Material | undefined)?.dispose();
  }
}
