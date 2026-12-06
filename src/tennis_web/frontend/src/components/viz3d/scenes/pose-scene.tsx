"use client";

import type { PanelLayout, PanelView } from "@/lib/viz3d/panels";
import type { PoseSequence } from "@/lib/viz3d/skeleton";
import type { FrameState } from "@/lib/viz3d/view";

import { SkeletonFigure } from "../three/skeleton-layer";
import { Panel, Stage } from "../three/stage";

export interface PoseSceneProps {
  frame: FrameState;
  /** One panel per entry; each panel draws its sequences, seen from its own `view` when given. */
  panels: readonly { key: string; sequences: readonly PoseSequence[]; view: PanelView | null }[];
  layout: PanelLayout | null;
  time: number;
  ghostTimes: readonly number[];
}

/** Joint skeletons at one time, lit so the limbs read as 3D. Loaded lazily. */
export default function PoseScene({ frame, panels, layout, time, ghostTimes }: PoseSceneProps) {
  return (
    <Stage frame={frame} layout={layout} lit>
      {panels.map((panel, i) => (
        <Panel key={panel.key} index={i} view={panel.view}>
          {panel.sequences.map((s) => (
            <SkeletonFigure key={s.id} sequence={s} time={time} ghostTimes={ghostTimes} />
          ))}
        </Panel>
      ))}
    </Stage>
  );
}
