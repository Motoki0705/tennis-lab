"use client";

import type { PanelLayout } from "@/lib/viz3d/panels";
import type { TrajectoryCategory, TrajectoryItem } from "@/lib/viz3d/trajectories";
import type { FrameState } from "@/lib/viz3d/view";

import { Panel, Stage } from "../three/stage";
import { TrajectoryLayer } from "../three/trajectory-layer";

export interface TrajectoryPanel {
  key: string;
  items: readonly TrajectoryItem[];
}

export interface TrajectorySceneProps {
  frame: FrameState;
  panels: readonly TrajectoryPanel[];
  layout: PanelLayout | null;
  categories: readonly TrajectoryCategory[];
  selectedId: string | null;
  hoveredId: string | null;
  onHover: (id: string | null) => void;
  onSelect: (id: string | null) => void;
}

/** Trajectories on the court, in one view or in synchronised panels. Loaded lazily. */
export default function TrajectoryScene({ frame, panels, layout, categories, selectedId, hoveredId, onHover, onSelect }: TrajectorySceneProps) {
  return (
    <Stage frame={frame} layout={layout} onPointerMissed={() => onSelect(null)}>
      {panels.map((panel, i) => (
        <Panel key={panel.key} index={i}>
          <TrajectoryLayer
            items={panel.items}
            categories={categories}
            selectedId={selectedId}
            hoveredId={hoveredId}
            onHover={frame.coarsePointer ? undefined : onHover}
            onSelect={onSelect}
          />
        </Panel>
      ))}
    </Stage>
  );
}
