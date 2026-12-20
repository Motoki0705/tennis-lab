"use client";

import { useEffect, useState } from "react";

import { PoseView } from "@/components/viz3d/pose-view";
import { Button } from "@/components/ui/button";
import { Skeleton } from "@/components/ui/skeleton";
import type { FormShot, FormStroke } from "@/lib/analysis/form";
import type { PlayerCard } from "@/lib/analysis/players";
import { OWN_ERROR_LABEL } from "@/lib/analysis/point-finish";
import { checkShotPoseDetail, shotPoseSequence, type ShotPoseDetail } from "@/lib/contract/shot-pose";
import { STROKE_LABEL } from "@/lib/format";
import { SLOT } from "@/lib/viz3d/palette";
import type { PoseSequence } from "@/lib/viz3d/skeleton";
import type { OpenDrawer } from "./drawer-state";

/** On the dark 3D stage: success a light slate, a miss the stage's violet (the page's miss hue). */
const SUCCESS_COLOR = "#a3b1bf";
const MISS_COLOR = SLOT.violet;

type Loaded = { kind: "loading" } | { kind: "pose"; sequence: PoseSequence } | { kind: "none" } | { kind: "failed"; stale: boolean };

async function readPose(matchId: string, generation: string, shot: FormShot, signal: AbortSignal): Promise<ShotPoseDetail | "stale"> {
  const response = await fetch(
    `/api/matches/${encodeURIComponent(matchId)}/shot-poses/${encodeURIComponent(shot.shotId)}?generation=${encodeURIComponent(generation)}`,
    { cache: "no-store", signal },
  );
  if (response.status === 409) return "stale";
  if (!response.ok) throw new Error(`Shot pose ${shot.shotId} answered ${response.status}.`);
  const detail = (await response.json()) as ShotPoseDetail;
  checkShotPoseDetail(detail, generation);
  if (detail.shot.shotId !== shot.shotId) throw new Error(`Asked for shot pose ${shot.shotId}, received ${detail.shot.shotId}.`);
  return detail;
}

function useShotPose(matchId: string, generation: string, shot: FormShot | null, label: string, color: string): Loaded | null {
  const [state, setState] = useState<{ key: string; loaded: Loaded } | null>(null);
  const key = shot?.shotId ?? null;
  useEffect(() => {
    if (shot === null || key === null) return;
    const controller = new AbortController();
    readPose(matchId, generation, shot, controller.signal).then(
      (detail) => {
        if (detail === "stale") return setState({ key, loaded: { kind: "failed", stale: true } });
        const sequence = shotPoseSequence(detail, { id: shot.shotId, label, color, point: null });
        setState({ key, loaded: "missingReason" in sequence ? { kind: "none" } : { kind: "pose", sequence } });
      },
      (error: unknown) => {
        if (controller.signal.aborted) return;
        console.error(error);
        setState({ key, loaded: { kind: "failed", stale: false } });
      },
    );
    return () => controller.abort();
  }, [matchId, generation, shot, key, label, color]);
  if (shot === null) return null;
  return state?.key === key ? state.loaded : { kind: "loading" };
}

/**
 * The representative success and one miss of a stroke, overlaid at the
 * contact on the hitter's hips and facing (`PoseView`, player variant). Each
 * shot's skeleton is read when the comparison opens; the miss opens in the
 * page's video drawer.
 */
export function FormCompare({ matchId, generation, stroke, success, miss, player, open }: {
  matchId: string;
  generation: string;
  stroke: FormStroke;
  success: FormShot | null;
  miss: FormShot | null;
  player: PlayerCard;
  open: OpenDrawer;
}) {
  const missLabel = miss?.kind ? `ミス（${OWN_ERROR_LABEL[miss.kind]}）` : "ミス";
  const successPose = useShotPose(matchId, generation, success, "成功（代表）", SUCCESS_COLOR);
  const missPose = useShotPose(matchId, generation, miss, missLabel, MISS_COLOR);
  const states = [successPose, missPose].filter((state): state is Loaded => state !== null);
  const sequences = states.flatMap((state) => (state.kind === "pose" ? [state.sequence] : []));
  const loading = states.some((state) => state.kind === "loading");
  const stale = states.some((state) => state.kind === "failed" && state.stale);
  const failed = states.some((state) => state.kind === "failed" && !state.stale);
  const notes = [
    success === null && "代表になる成功の打球がありません。",
    miss === null && "姿勢がわかるミスの打球がありません。",
    successPose?.kind === "none" && "成功の打球は骨格を表示できません。",
    missPose?.kind === "none" && "このミスの打球は骨格を表示できません。",
  ].filter((note): note is string => typeof note === "string");
  const name = STROKE_LABEL[stroke];

  return (
    <section aria-label={`${name}の成功とミスの3D比較`} className="flex flex-col gap-3 rounded-2xl border bg-card p-3" data-testid="form-compare">
      <h3 className="text-sm font-semibold">{player.name}の{name}: 成功（代表）と{missLabel}</h3>
      {stale ? (
        <p role="status" className="text-sm text-muted-foreground">集計が更新されました。ページを読み込み直してください。</p>
      ) : failed ? (
        <p role="status" className="text-sm text-muted-foreground">姿勢を読み込めませんでした。少し待ってからもう一度開いてください。</p>
      ) : loading ? (
        <Skeleton className="h-72 w-full rounded-xl" data-testid="form-compare-loading" />
      ) : sequences.length > 0 ? (
        <PoseView title={`${name}の成功とミス`} sequences={sequences} variant="player" height="clamp(260px, 48vh, 440px)" />
      ) : null}
      {notes.length > 0 && <p className="text-xs text-muted-foreground">{notes.join(" ")}</p>}
      <div className="flex flex-wrap gap-2">
        {miss && (
          <Button className="min-h-11" onClick={() => open({ kind: "point", pointId: miss.pointId, shotId: miss.shotId })} data-testid="form-miss-video">
            このミスを映像で見る
          </Button>
        )}
        {success && (
          <Button variant="outline" className="min-h-11" onClick={() => open({ kind: "point", pointId: success.pointId, shotId: success.shotId })}>
            成功の映像を見る
          </Button>
        )}
      </div>
    </section>
  );
}
