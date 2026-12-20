"use client";

import { useState } from "react";

import { CourtSvg } from "@/components/court/court-svg";
import { ShotMark } from "@/components/court/shot-mark";
import { SideChip } from "@/components/match/side-chip";
import { PointVideo } from "@/components/points/point-video";
import type { PointView } from "@/lib/analysis/page-model";
import type { SideId } from "@/lib/contract/types";
import { cn } from "@/lib/utils";

const sideColor = (side: SideId | null) => (side === "A" ? "var(--side-a)" : side === "B" ? "var(--side-b)" : "var(--muted-foreground)");

/** Every shot of the point from above: contact, flight line and landing, numbered in order. */
function RallyDiagram({ point, activeShot, onShot }: { point: PointView; activeShot: string | null; onShot: (id: string) => void }) {
  return (
    <CourtSvg title={`ポイント${point.index}の打球の流れ`} className="max-h-[22rem]">
      {point.shots.map((shot) => {
        if (!shot.contact) return null;
        const end = shot.landing ?? (shot.netFault ? { x: shot.contact.x * 0.5, y: 0, estimated: false } : null);
        const color = sideColor(shot.hitterSide);
        return (
          <g key={shot.id} opacity={activeShot !== null && activeShot !== shot.id ? 0.25 : 1} onClick={() => onShot(shot.id)} className="cursor-pointer">
            {end && (
              <line x1={shot.contact.x} y1={shot.contact.y} x2={end.x} y2={end.y} stroke={color} strokeWidth={0.13}
                strokeDasharray={end.estimated ? "0.3 0.2" : undefined} strokeLinecap="round" />
            )}
            <circle cx={shot.contact.x} cy={shot.contact.y} r={0.62} fill={color} stroke="white" strokeWidth={0.1} />
            <text x={shot.contact.x} y={-shot.contact.y} transform="scale(1,-1)" textAnchor="middle" dominantBaseline="central" fontSize={0.72} fontWeight={700} fill="white">
              {shot.index}
            </text>
            {shot.landing && <ShotMark x={shot.landing.x} y={shot.landing.y} color={color} call={shot.landing.call} estimated={shot.landing.estimated} r={0.2} />}
          </g>
        );
      })}
    </CourtSvg>
  );
}

/** One point: video first, then its shots on the court and as a list; a linked shot starts highlighted. */
export function PointDetail({ matchId, point, shotId }: { matchId: string; point: PointView; shotId: string | null }) {
  const [activeShot, setActiveShot] = useState<string | null>(point.shots.some(({ id }) => id === shotId) ? shotId : null);
  const toggle = (id: string) => setActiveShot((current) => (current === id ? null : id));
  return (
    <div className="flex flex-col gap-4" data-testid="point-detail">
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
      <div className="grid grid-cols-[minmax(0,9rem)_minmax(0,1fr)] gap-3">
        <div className="self-start overflow-hidden rounded-xl bg-court-apron">
          <RallyDiagram point={point} activeShot={activeShot} onShot={toggle} />
        </div>
        <ol className="flex flex-col divide-y overflow-hidden rounded-xl border text-sm" aria-label="打球">
          {point.shots.map((shot) => (
            <li key={shot.id}>
              <button
                type="button"
                onClick={() => toggle(shot.id)}
                aria-pressed={activeShot === shot.id}
                data-shot={shot.id}
                className={cn(
                  "grid min-h-11 w-full grid-cols-[1.5rem_minmax(0,1fr)_auto] items-center gap-2 px-2.5 py-1.5 text-left outline-none transition-colors hover:bg-muted/60 focus-visible:ring-3 focus-visible:ring-ring/50 focus-visible:ring-inset motion-reduce:transition-none",
                  activeShot === shot.id && "bg-muted",
                )}
              >
                <span className="grid size-6 place-items-center rounded-full text-[11px] font-bold text-white" style={{ background: sideColor(shot.hitterSide) }}>
                  {shot.index}
                </span>
                <span className="min-w-0">
                  <span className="block truncate text-xs font-medium">{shot.hitterName ?? "打った人は不明"}</span>
                  <span className="block truncate text-[11px] text-muted-foreground">{shot.label}</span>
                </span>
                <span className="text-right text-[11px]">
                  {shot.speedKmh !== null && <span className="font-numeric block">{shot.speedKmh} km/h</span>}
                  <span className={cn("block", shot.result.error ? "font-medium text-status-critical" : "text-muted-foreground")}>{shot.result.text}</span>
                </span>
              </button>
            </li>
          ))}
        </ol>
      </div>
    </div>
  );
}
