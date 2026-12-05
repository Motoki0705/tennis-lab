"use client";

import type { CourtSide } from "@/lib/viz3d/side";
import type { PanelLayout } from "@/lib/viz3d/panels";
import type { DensityGrid, PositionSample } from "@/lib/viz3d/positions";
import type { FrameState } from "@/lib/viz3d/view";

import { DensitySurface, PositionPoints } from "../three/position-layer";
import { Panel, Stage } from "../three/stage";

export interface PositionPanel {
  key: string;
  samples: readonly PositionSample[];
  density: readonly { side: CourtSide; grid: DensityGrid }[];
}

export interface PositionSceneProps {
  frame: FrameState;
  panels: readonly PositionPanel[];
  layout: PanelLayout | null;
  showPoints: boolean;
  showDensity: boolean;
  /** Shared colour scale of the density across panels. */
  scaleMax: number;
  selectedId: string | null;
  onHover: (id: string | null) => void;
  onSelect: (id: string | null) => void;
}

/** Positions and their density on the court. Loaded lazily. */
export default function PositionScene({ frame, panels, layout, showPoints, showDensity, scaleMax, selectedId, onHover, onSelect }: PositionSceneProps) {
  return (
    <Stage frame={frame} layout={layout} onPointerMissed={() => onSelect(null)}>
      {panels.map((panel, i) => (
        <Panel key={panel.key} index={i}>
          {showDensity && panel.density.map((d) => <DensitySurface key={d.side} grid={d.grid} side={d.side} scaleMax={scaleMax} />)}
          {showPoints && (
            <PositionPoints samples={panel.samples} selectedId={selectedId} onSelect={onSelect} onHover={frame.coarsePointer ? undefined : onHover} />
          )}
        </Panel>
      ))}
    </Stage>
  );
}
