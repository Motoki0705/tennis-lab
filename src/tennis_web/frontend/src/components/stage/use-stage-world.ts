"use client";

import { type ComponentType, useEffect, useState } from "react";

import type { StageWorldProps } from "./three/stage-world";

/**
 * The part of the page that draws in 3D, fetched once it is wanted, so that
 * the first view does not carry three.js. `next/dynamic` would keep a failed
 * fetch for good; here it is tried again as soon as it is wanted again.
 */
export function useStageWorld(wanted: boolean, onError: () => void): { World: ComponentType<StageWorldProps> | null } {
  const [world, setWorld] = useState<{ World: ComponentType<StageWorldProps> | null }>({ World: null });
  const needed = wanted && world.World === null;
  useEffect(() => {
    if (!needed) return;
    let current = true;
    import("./three/stage-world").then(({ default: World }) => current && setWorld({ World }), (error: unknown) => {
      console.error("The 3D stage could not be loaded.", error);
      if (current) onError();
    });
    return () => {
      current = false;
    };
  }, [needed, onError]);
  return world;
}
