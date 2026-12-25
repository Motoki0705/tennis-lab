import type * as THREE from "three";

import type { BodyRig } from "@/lib/motion/rig";
import { readBodyRig } from "@/lib/motion/rig-file";

import { figureGeometry } from "./figure";

export interface RigAsset {
  rig: BodyRig;
  geometry: THREE.BufferGeometry;
}

let asset: RigAsset | null = null;

/** The figure's rig with the mesh every figure shares. */
export async function loadRigAsset(): Promise<RigAsset> {
  const rig = await readBodyRig();
  asset ??= { rig, geometry: figureGeometry(rig) };
  return asset;
}
