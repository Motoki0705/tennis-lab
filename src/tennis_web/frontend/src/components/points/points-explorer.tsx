"use client";

import { usePathname, useRouter, useSearchParams } from "next/navigation";
import { useEffect, useRef, useState } from "react";
import { AnimatePresence, motion, useReducedMotion } from "motion/react";
import { ChevronLeft, ChevronRight, CircleHelp, X } from "lucide-react";

import { MobileFilters } from "@/components/controls/mobile-filters";
import { CourtSvg } from "@/components/court/court-svg";
import { ShotMark } from "@/components/court/shot-mark";
import { SideChip } from "@/components/match/side-chip";
import { holdLabel } from "@/lib/contract/statistics-copy";
import { Button } from "@/components/ui/button";
import type { MatchSide, Point, SideId, TerminalCause } from "@/lib/contract/types";
import { CAUSE_LABEL, ERROR_CAUSES, pointCall, ROLE_LABEL, shotResultLabel, STROKE_LABEL, WINNER_SOURCE_LABEL } from "@/lib/format";
import { cn } from "@/lib/utils";
import { PointVideo } from "./point-video";

type WinnerFilter = "all" | SideId | "unknown";
type CauseFilter = "all" | TerminalCause;

const CAUSES: TerminalCause[] = ["winner", "unreturned", "net_error", "out_long", "out_wide", "double_fault", "unknown"];

function parse<T extends string>(value: string | null, allowed: readonly T[], fallback: T): T {
  return value !== null && (allowed as readonly string[]).includes(value) ? (value as T) : fallback;
}

const sideColor = (s: SideId | null) => (s === "A" ? "var(--side-a)" : s === "B" ? "var(--side-b)" : "var(--muted-foreground)");

function WinnerTag({ point }: { point: Point }) {
  if (!point.winner) {
    return (
      <span className="inline-flex items-center gap-1 rounded-full border border-dashed px-2 py-0.5 text-[11px] text-muted-foreground">
        <CircleHelp className="size-3" aria-hidden />
        勝敗不明
      </span>
    );
  }
  const source = WINNER_SOURCE_LABEL[point.winner.source];
  return (
    <span className="inline-flex items-center gap-1.5 text-xs">
      <SideChip side={point.winner.side} className="size-4 text-[10px]" />
      の得点
      {source && (
        <span className={cn("rounded-full border px-1.5 text-[10px] text-muted-foreground", point.winner.source === "inferred" && "border-dashed")}>
          {source}
        </span>
      )}
    </span>
  );
}

function RallyDiagram({ point, activeShot, onShot }: { point: Point; activeShot: string | null; onShot: (id: string) => void }) {
  return (
    <CourtSvg title={`ポイント${point.index}の打球の流れ`} className="max-h-[28rem]">
      {point.shots.map((s) => {
        if (!s.contact) return null;
        const end = s.landing ?? (s.netFault ? { x: s.contact.x * 0.5, y: 0 } : null);
        const color = sideColor(s.hitter.side);
        const dim = activeShot !== null && activeShot !== s.id;
        return (
          <g key={s.id} opacity={dim ? 0.25 : 1} onClick={() => onShot(s.id)} className="cursor-pointer">
            {end && (
              <line
                x1={s.contact.x}
                y1={s.contact.y}
                x2={end.x}
                y2={end.y}
                stroke={color}
                strokeWidth={0.13}
                strokeDasharray={s.landing?.source === "estimated" ? "0.3 0.2" : undefined}
                strokeLinecap="round"
              />
            )}
            <circle cx={s.contact.x} cy={s.contact.y} r={0.62} fill={color} stroke="white" strokeWidth={0.1} />
            <text
              x={s.contact.x}
              y={-s.contact.y}
              transform="scale(1,-1)"
              textAnchor="middle"
              dominantBaseline="central"
              fontSize={0.72}
              fontWeight={700}
              fill="white"
            >
              {s.index}
            </text>
            {s.landing && (
              <ShotMark x={s.landing.x} y={s.landing.y} color={color} call={s.landing.call} estimated={s.landing.source === "estimated"} r={0.2} />
            )}
          </g>
        );
      })}
    </CourtSvg>
  );
}

function PointDetail({
  matchId,
  point,
  initialShot,
  onClose,
}: {
  matchId: string;
  point: Point;
  /** Shot to highlight on arrival, e.g. from the stroke or zone screen. */
  initialShot: string | null;
  onClose: () => void;
}) {
  const [activeShot, setActiveShot] = useState<string | null>(initialShot);
  return (
    <motion.div
      key={point.id}
      initial={{ opacity: 0, y: 8 }}
      animate={{ opacity: 1, y: 0 }}
      exit={{ opacity: 0 }}
      transition={{ duration: 0.2 }}
      className="flex flex-col gap-4 rounded-2xl border bg-card p-4 sm:p-5"
    >
      <div className="flex items-start justify-between gap-3">
        <div>
          <p className="text-xs text-muted-foreground">
            {point.gameIndex === null ? "ゲーム不明" : `第${point.gameIndex + 1}ゲーム`}
            {point.scoreBefore && ` ・ 開始時 ${pointCall(point.scoreBefore, point.server?.side ?? null)}`}
            {point.server?.displayName && ` ・ サーブ ${point.server.displayName}`}
          </p>
          <h3 className="text-lg font-semibold">ポイント {point.index}</h3>
          <div className="mt-1 flex flex-wrap items-center gap-2 text-sm">
            <WinnerTag point={point} />
            <span className="text-muted-foreground">・{CAUSE_LABEL[point.terminalCause]}</span>
            <span className="text-muted-foreground">・{point.rallyLength ?? "?"}球</span>
          </div>
          {point.winnerHoldReason && <p className="mt-1 text-xs">勝敗の保留　{holdLabel(point.winnerHoldReason)}</p>}
          {point.terminalCauseHoldReason && <p className="mt-1 text-xs">終了原因の保留　{holdLabel(point.terminalCauseHoldReason)}</p>}
        </div>
        <button onClick={onClose} aria-label="閉じる" className="grid size-11 shrink-0 place-items-center rounded-md text-muted-foreground hover:bg-muted lg:hidden">
          <X className="size-4" />
        </button>
      </div>

      <PointVideo matchId={matchId} pointId={point.id} available={point.media.videoAvailable} />

      <div className="grid grid-cols-1 gap-4 md:grid-cols-[minmax(0,15rem)_minmax(0,1fr)]">
        <div className="overflow-hidden rounded-xl bg-court-apron">
          <RallyDiagram point={point} activeShot={activeShot} onShot={(id) => setActiveShot(id === activeShot ? null : id)} />
        </div>
        <ol className="flex flex-col divide-y overflow-hidden rounded-xl border text-sm">
          {point.shots.map((s) => (
            <li key={s.id}>
              <button
                onClick={() => setActiveShot(s.id === activeShot ? null : s.id)}
                aria-pressed={activeShot === s.id}
                className={cn(
                  "grid w-full grid-cols-[1.75rem_minmax(0,1fr)_auto] items-center gap-2 px-3 py-2 text-left transition hover:bg-muted/60",
                  activeShot === s.id && "bg-muted",
                )}
              >
                <span
                  className="grid size-6 place-items-center rounded-full text-[11px] font-bold text-white"
                  style={{ background: sideColor(s.hitter.side) }}
                >
                  {s.index}
                </span>
                <span className="min-w-0">
                  <span className="block truncate">
                    {s.hitter.displayName ?? "打った人は不明"}
                    {s.hitter.status === "estimated" && <span className="ml-1 text-[10px] text-muted-foreground">（推定）</span>}
                  </span>
                  <span className="block truncate text-xs text-muted-foreground">
                    {s.role ? ROLE_LABEL[s.role] : "役割不明"} ・ {s.stroke ? STROKE_LABEL[s.stroke] : "打ち方不明"}
                  </span>
                </span>
                <span className="text-right text-xs">
                  <span className="font-numeric block">{s.speedKmh !== null ? `${Math.round(s.speedKmh)} km/h` : "—"}</span>
                  <span className={cn("block", shotResultLabel(s).error ? "font-medium text-status-critical" : "text-muted-foreground")}>
                    {shotResultLabel(s).text}
                  </span>
                </span>
              </button>
            </li>
          ))}
        </ol>
      </div>
    </motion.div>
  );
}

export function PointsExplorer({ matchId, sides, points }: {
  matchId: string; sides: [MatchSide, MatchSide]; points: Point[];
}) {
  const router = useRouter();
  const pathname = usePathname();
  const params = useSearchParams();
  const detailRef = useRef<HTMLDivElement>(null);
  const listRef = useRef<HTMLDivElement>(null);
  const reduceMotion = useReducedMotion();

  const winner = parse<WinnerFilter>(params.get("winner"), ["all", "A", "B", "unknown"], "all");
  const cause = parse<CauseFilter>(params.get("cause"), ["all", ...CAUSES], "all");
  const loser = parse<"all" | SideId>(params.get("loser"), ["all", "A", "B"], "all");
  const pointIds = params.getAll("point");
  const selected = pointIds.length === 1 ? points.find(({ id }) => id === pointIds[0]) : undefined;
  const linkedShot = params.get("shot");

  const setParam = (updates: Record<string, string | null>) => {
    const next = new URLSearchParams(params);
    for (const [k, v] of Object.entries(updates)) {
      if (v === null) next.delete(k);
      else next.set(k, v);
    }
    router.replace(`${pathname}?${next}`, { scroll: false });
  };
  const openPoint = (point: Point) => setParam({ point: point.id, shot: null });
  const closePoint = () => {
    setParam({ point: null, shot: null });
    listRef.current?.scrollIntoView({ behavior: reduceMotion ? "instant" : "smooth", block: "start" });
  };

  const filtered = points.filter((p) => {
    if (winner === "unknown" && p.winner) return false;
    if ((winner === "A" || winner === "B") && p.winner?.side !== winner) return false;
    if (loser !== "all" && (!p.winner || p.winner.side === loser)) return false;
    if (cause !== "all" && p.terminalCause !== cause) return false;
    return true;
  });

  useEffect(() => {
    if (selected && window.matchMedia("(max-width: 1023px)").matches) {
      detailRef.current?.scrollIntoView({ behavior: reduceMotion ? "instant" : "smooth", block: "start" });
    }
  }, [selected, reduceMotion]);

  const selectedIndex = selected ? filtered.findIndex(({ id }) => id === selected.id) : -1;
  const previous = selectedIndex > 0 ? filtered[selectedIndex - 1] : undefined;
  const next = selectedIndex >= 0 ? filtered[selectedIndex + 1] : undefined;
  const loserLabel = loser !== "all" ? sides.find((s) => s.id === loser)?.label : null;
  const winnerLabel = winner === "unknown" ? "勝敗不明" : sides.find((side) => side.id === winner)?.label;
  const filterSelection = [winnerLabel, cause === "all" ? null : CAUSE_LABEL[cause]].filter(Boolean).join("・");

  return (
    <div className="grid grid-cols-1 gap-6 lg:grid-cols-[minmax(0,22rem)_minmax(0,1fr)]">
      <div ref={listRef} className="flex scroll-mt-16 flex-col gap-3">
        <MobileFilters selection={filterSelection || "すべてのポイント"}>
          <div className="flex flex-wrap gap-2">
            <select
              aria-label="得点したペア"
              value={winner}
              onChange={(e) => setParam({ winner: e.target.value === "all" ? null : e.target.value, loser: null })}
              className="min-h-11 max-w-full rounded-lg border bg-card px-3 text-base sm:min-h-9 sm:text-sm"
            >
              <option value="all">得点: すべて</option>
              {sides.map((s) => (
                <option key={s.id} value={s.id}>
                  {s.label}の得点
                </option>
              ))}
              <option value="unknown">勝敗不明</option>
            </select>
            <select
              aria-label="終わり方"
              value={cause}
              onChange={(e) => setParam({ cause: e.target.value === "all" ? null : e.target.value })}
              className="min-h-11 max-w-full rounded-lg border bg-card px-3 text-base sm:min-h-9 sm:text-sm"
            >
              <option value="all">終わり方: すべて</option>
              {CAUSES.map((c) => (
                <option key={c} value={c}>
                  {CAUSE_LABEL[c]}
                </option>
              ))}
            </select>
          </div>
        </MobileFilters>
        {loserLabel && (
          <button
            onClick={() => setParam({ loser: null })}
            className="inline-flex min-h-11 w-fit items-center gap-1.5 rounded-full bg-muted px-3 py-1 text-xs hover:bg-muted/70"
          >
            {loserLabel}の失点だけ
            <X className="size-3" aria-label="解除" />
          </button>
        )}
        <p className="text-xs text-muted-foreground">
          {filtered.length} / {points.length} ポイント
        </p>
        <ol aria-label="ポイント一覧" className="flex max-h-72 flex-col gap-1.5 overflow-y-auto pr-1 lg:max-h-[40rem]">
          {filtered.map((p) => {
            const isError = ERROR_CAUSES.includes(p.terminalCause);
            const isSelected = p.id === selected?.id;
            return (
              <li key={p.id}>
                <button
                  onClick={() => openPoint(p)}
                  aria-current={isSelected ? "true" : undefined}
                  className={cn(
                    "flex w-full items-center gap-3 rounded-xl border bg-card px-3 py-2.5 text-left transition hover:border-primary/30",
                    isSelected && "border-primary/50 ring-2 ring-primary/15",
                  )}
                >
                  <span className="font-numeric w-7 text-sm font-semibold text-muted-foreground">{p.index}</span>
                  <span className="flex min-w-0 flex-1 flex-col gap-0.5">
                    <span className="flex items-center gap-2">
                      <WinnerTag point={p} />
                    </span>
                    <span className="truncate text-xs text-muted-foreground">
                      {p.gameIndex === null ? "ゲーム不明" : `第${p.gameIndex + 1}G`}{p.scoreBefore && ` ${pointCall(p.scoreBefore, p.server?.side ?? null)}`} ・{" "}
                      <span className={cn(isError && "text-foreground")}>{CAUSE_LABEL[p.terminalCause]}</span> ・ {p.rallyLength ?? "?"}球
                    </span>
                  </span>
                  {p.server && (
                    <span className="flex flex-col items-center text-[10px] text-muted-foreground">
                      サーブ
                      <SideChip side={p.server.side} className="size-4 text-[10px]" />
                      {p.server.displayName && <span className="max-w-20 truncate" title={p.server.displayName}>{p.server.displayName}</span>}
                    </span>
                  )}
                </button>
              </li>
            );
          })}
          {filtered.length === 0 && <li className="rounded-xl border border-dashed p-6 text-center text-sm text-muted-foreground">条件に合うポイントはありません。</li>}
        </ol>
      </div>
      <div ref={detailRef} className="scroll-mt-20">
        {selectedIndex >= 0 && (
          <nav aria-label="前後のポイント" className="mb-3 grid grid-cols-2 gap-2">
            <Button variant="outline" className="min-h-11" disabled={!previous} onClick={() => previous && openPoint(previous)}>
              <ChevronLeft aria-hidden /> 前のポイント
            </Button>
            <Button variant="outline" className="min-h-11" disabled={!next} onClick={() => next && openPoint(next)}>
              次のポイント <ChevronRight aria-hidden />
            </Button>
          </nav>
        )}
        <AnimatePresence mode="wait">
          {selected ? (
            <PointDetail
              key={selected.id}
              matchId={matchId}
              point={selected}
              initialShot={selected.shots.some((s) => s.id === linkedShot) ? linkedShot : null}
              onClose={closePoint}
            />
          ) : (
            <motion.div
              key="empty"
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              className="hidden h-full min-h-80 place-items-center rounded-2xl border border-dashed text-sm text-muted-foreground lg:grid"
            >
              左の一覧からポイントを選んでください。
            </motion.div>
          )}
        </AnimatePresence>
      </div>
    </div>
  );
}
