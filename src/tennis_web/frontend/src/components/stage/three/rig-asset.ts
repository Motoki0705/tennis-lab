import type * as THREE from "three";

import { type BodyRig, parseRig, type RigDescriptor } from "@/lib/motion/rig";

import descriptor from "../../../../public/body/body.json";
import { figureGeometry } from "./figure";

export interface RigAsset {
  rig: BodyRig;
  geometry: THREE.BufferGeometry;
}

let asset: Promise<RigAsset> | null = null;

/** The figure's mesh and rig, fetched once per visit. A failed fetch is tried again by the next caller. */
export function loadRigAsset(): Promise<RigAsset> {
  asset ??= (async () => {
    const response = await fetch(`/body/${descriptor.payload.file}?v=${descriptor.payload.sha256.slice(0, 12)}`);
    if (!response.ok) throw new Error(`The body rig answered ${response.status}.`);
    const rig = parseRig(descriptor as unknown as RigDescriptor, await response.arrayBuffer());
    return { rig, geometry: figureGeometry(rig) };
  })().catch((error) => {
    asset = null;
    throw error;
  });
  return asset;
}
