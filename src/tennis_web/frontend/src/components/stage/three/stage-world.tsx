"use client";

import { type ComponentProps, useEffect, useState } from "react";

import type { PlayerCard } from "@/lib/analysis/players";
import type { PointClip } from "@/lib/motion/clip";
import type { PlaybackClock } from "@/lib/stage/clock";
import { STAGE } from "@/lib/stage/palette";

import type { LabelBoard } from "../labels";
import { FormLayer } from "./form-layer";
import { LiveCast } from "./live-cast";
import { ReplayLayer } from "./replay-layer";
import { loadRigAsset, type RigAsset } from "./rig-asset";
import { Prepared } from "./shaders";
import { ShotsLayer } from "./shots-layer";
import { StageCanvas, type StageCameraProps } from "./stage-canvas";

export interface StageWorldProps {
  camera: StageCameraProps;
  board: LabelBoard;
  players: readonly PlayerCard[];
  selectedId: string | null;
  hiddenId: string | null;
  /** The people on the court and the time they are shown at. */
  moment: { clip: PointClip; clock: PlaybackClock; contacts: readonly number[]; still: boolean } | null;
  shots: Omit<ComponentProps<typeof ShotsLayer>, "board"> | null;
  /** Two swings in the studio. */
  form: Omit<ComponentProps<typeof FormLayer>, "board" | "asset" | "players"> | null;
  /** Told when the first picture is there. */
  onDrawn: () => void;
  onLost: () => void;
  /** Changing it reads the figures again after a failure. */
  figureAttempt: number;
  /** Told when the figures are read, or could not be. */
  onFigures: (state: "ready" | "failed") => void;
}

/** Everything the page draws in 3D, in one lazily loaded piece. */
export default function StageWorld({ camera, board, players, selectedId, hiddenId, moment, shots, form, onDrawn, onLost, figureAttempt, onFigures }: StageWorldProps) {
  const [live] = useState(() => new LiveCast());
  const [asset, setAsset] = useState<RigAsset | null>(null);
  const wanted = (moment !== null || form !== null) && asset === null;
  useEffect(() => {
    if (!wanted) return;
    let current = true;
    loadRigAsset().then((loaded) => {
      if (!current) return;
      setAsset(loaded);
      onFigures("ready");
    }, (error: unknown) => {
      console.error("The figures could not be loaded.", error);
      if (current) onFigures("failed");
    });
    return () => {
      current = false;
    };
  }, [wanted, figureAttempt, onFigures]);
  return (
    <StageCanvas live={live} board={board} camera={camera} background={STAGE.background} onDrawn={onDrawn} onLost={onLost}>
      {shots && <Prepared key="shots"><ShotsLayer {...shots} board={board} /></Prepared>}
      {moment && asset && (
        <Prepared key={`replay:${moment.clip.pointId}`}>
          <ReplayLayer asset={asset} {...moment} players={players} selectedId={selectedId} hiddenId={hiddenId} live={live} board={board} />
        </Prepared>
      )}
      {form && asset && <Prepared key={`form:${form.scene.id}`}><FormLayer asset={asset} {...form} players={players} board={board} /></Prepared>}
    </StageCanvas>
  );
}
