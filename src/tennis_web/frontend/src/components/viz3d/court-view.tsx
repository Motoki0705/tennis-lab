"use client";

import dynamic from "next/dynamic";

import { CourtSvg } from "@/components/court/court-svg";
import type { ViewPreset } from "@/lib/viz3d/view";

import { VizFrame } from "./viz-frame";

const CourtScene = dynamic(() => import("./scenes/court-scene"), { ssr: false });

/** The empty 3D court with the preset views and, optionally, the coordinate axes. */
export function CourtView({
  title,
  showAxes = false,
  initialView = "behind_a",
  height,
  showPerf,
}: {
  title: string;
  showAxes?: boolean;
  initialView?: ViewPreset;
  height?: string;
  showPerf?: boolean;
}) {
  return (
    <VizFrame label={title} initialView={initialView} height={height} showPerf={showPerf} fallback={<CourtSvg title={title} className="rounded-xl" />}>
      {(frame) => <CourtScene frame={frame} showAxes={showAxes} />}
    </VizFrame>
  );
}
