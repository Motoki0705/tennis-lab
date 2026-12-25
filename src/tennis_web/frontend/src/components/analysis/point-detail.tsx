"use client";

import { SideChip } from "@/components/match/side-chip";
import { PointVideo } from "@/components/points/point-video";
import type { PointView } from "@/lib/analysis/page-model";
import type { SideId } from "@/lib/contract/types";
import { cn } from "@/lib/utils";

const sideColor = (side: SideId | null) => (side === "A" ? "var(--side-a)" : side === "B" ? "var(--side-b)" : "var(--muted-foreground)");

/** One point beside its 3D playback: how it ended, every shot in order (press one to see it), and the video. */
export function PointDetail({ matchId, point, shotId, onShot }: {
  matchId: string;
  point: PointView;
  /** The shot in play. */
  shotId: string | null;
  onShot: (shotId: string) => void;
}) {
  return (
    <div className="flex flex-col gap-3" data-testid="point-detail">
      <div className="flex flex-wrap items-center gap-x-2 gap-y-1 text-sm">
        {point.winnerSide ? (
          <span className="inline-flex items-center gap-1.5"><SideChip side={point.winnerSide} className="size-4 text-[10px]" />の得点</span>
        ) : (
          <span className="text-muted-foreground">勝敗不明</span>
        )}
        <span className="text-muted-foreground">・{point.causeLabel}</span>
        {point.rallyLength !== null && <span className="text-muted-foreground">・{point.rallyLength}球</span>}
        {point.serverName && <span className="text-muted-foreground">・サーブ {point.serverName}</span>}
      </div>
      <PointVideo key={point.id} matchId={matchId} pointId={point.id} available={point.videoAvailable} />
      <ol className="flex flex-col divide-y overflow-hidden rounded-xl bg-white/4 text-sm" aria-label="打球">
        {point.shots.map((shot) => (
          <li key={shot.id}>
            <button
              type="button"
              onClick={() => onShot(shot.id)}
              aria-current={shotId === shot.id ? "true" : undefined}
              data-shot={shot.id}
              className={cn(
                "relative grid min-h-11 w-full grid-cols-[1.5rem_minmax(0,1fr)_auto] items-center gap-2.5 px-3 py-1.5 text-left outline-none transition-colors hover:bg-white/6 focus-visible:ring-3 focus-visible:ring-ring/50 focus-visible:ring-inset motion-reduce:transition-none",
                shotId === shot.id && "bg-white/10 before:absolute before:inset-y-1.5 before:left-0 before:w-0.75 before:rounded-full before:bg-primary",
              )}
            >
              <span className="grid size-6 place-items-center rounded-full text-[11px] font-bold text-white" style={{ background: sideColor(shot.hitterSide) }}>
                {shot.index}
              </span>
              <span className="min-w-0">
                <span className="block truncate text-[13px] font-medium">{shot.hitterName ?? "打った人は不明"}</span>
                <span className="block truncate text-[11px] text-muted-foreground">{shot.label}</span>
              </span>
              <span className="text-right text-[11px]">
                {shot.speedKmh !== null && <span className="font-numeric block">{shot.speedKmh} km/h</span>}
                <span className={cn("block", shot.miss ? "font-medium text-status-critical" : "text-muted-foreground")}>{shot.result}</span>
              </span>
            </button>
          </li>
        ))}
      </ol>
    </div>
  );
}
