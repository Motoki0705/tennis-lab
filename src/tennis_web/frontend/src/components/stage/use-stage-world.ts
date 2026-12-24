"use client";

import { type ComponentType, useEffect, useState } from "react";

import { importStageWorld } from "./prepare";
import type { StageWorldProps } from "./three/stage-world";

/**
 * The part of the page that draws in 3D, once it is wanted and fetched.
 * `next/dynamic` would keep a failed fetch for good; here it is tried again as
 * soon as it is wanted again.
 */
export function useStageWorld(wanted: boolean, onError: () => void): { World: ComponentType<StageWorldProps> | null } {
  const [world, setWorld] = useState<{ World: ComponentType<StageWorldProps> | null }>({ World: null });
  const needed = wanted && world.World === null;
  useEffect(() => {
    if (!needed) return;
    let current = true;
    importStageWorld().then(({ default: World }) => current && setWorld({ World }), (error: unknown) => {
      console.error("The 3D stage could not be loaded.", error);
      if (current) onError();
    });
    return () => {
      current = false;
    };
  }, [needed, onError]);
  return world;
}
