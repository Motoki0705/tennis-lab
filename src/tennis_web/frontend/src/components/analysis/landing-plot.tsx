"use client";

import { CourtSvg } from "@/components/court/court-svg";
import { ShotMark } from "@/components/court/shot-mark";
import type { LandingCall } from "@/lib/contract/types";

export interface LandingDot {
  key: string;
  /** Facing up: the shot travels towards +y. */
  x: number;
  y: number;
  call: LandingCall;
  color: string;
  onSelect: (() => void) | null;
}

/**
 * Top view of the far half with one mark per landing. A mark can be pressed
 * to open its point; the same points are also reachable from a button beside
 * the plot, so the marks stay out of the tab order.
 */
export function LandingPlot({ title, dots }: { title: string; dots: readonly LandingDot[] }) {
  return (
    <div className="overflow-hidden rounded-xl bg-court-apron">
      <CourtSvg title={title} half="far" className="max-h-80">
        {dots.map((dot) => (
          <g key={dot.key} onClick={dot.onSelect ?? undefined} className={dot.onSelect ? "cursor-pointer" : undefined}>
            {dot.onSelect && <circle cx={dot.x} cy={dot.y} r={0.55} fill="transparent" />}
            <ShotMark x={dot.x} y={dot.y} color={dot.color} call={dot.call} estimated={false} r={0.22} />
          </g>
        ))}
      </CourtSvg>
    </div>
  );
}
