"use client";

import { MatchLink } from "@/components/match/match-link";
import { usePathname, useRouter, useSearchParams } from "next/navigation";
import { useState } from "react";
import { AnimatePresence, motion } from "motion/react";
import { ArrowUp, X } from "lucide-react";

import { MobileFilters } from "@/components/controls/mobile-filters";
import { parseParam, Segmented } from "@/components/controls/segmented";
import { PlayerPicker } from "@/components/controls/player-picker";
import { SideChip } from "@/components/match/side-chip";
import { matchesSubject, shotSubject } from "@/lib/contract/metric-subject";
import type { MatchSide, MetricCell, MetricDefinition, PlayerRef, Shot, ShotRole, SideId } from "@/lib/contract/types";
import { DEPTH_LABEL, depthZone, facingUp, type DepthZone } from "@/lib/court/geometry";
import { ROLE_LABEL, SIDE_COLOR, STROKE_LABEL } from "@/lib/format";
import { CourtOrientationNotice, CourtSvg } from "./court-svg";
import { CourtMetrics } from "./conditional-metrics";
import { ShotMark } from "./shot-mark";

export interface ExplorerShot extends Shot {
  pointId: string;
  pointIndex: number;
}

type RoleFilter = ShotRole | "all";
type ResultFilter = "all" | "in" | "out" | "net";
type Layer = "landing" | "contact";

const ROLE_OPTIONS: [RoleFilter, string][] = [
  ["all", "すべて"],
  ["serve", ROLE_LABEL.serve],
  ["return", ROLE_LABEL.return],
  ["rally", ROLE_LABEL.rally],
];
const RESULT_OPTIONS: [ResultFilter, string][] = [
  ["all", "すべて"],
  ["in", "イン"],
  ["out", "アウト"],
  ["net", "ネット"],
];

function Share({ label, count, total, color }: { label: string; count: number; total: number; color: string }) {
  const share = count / total;
  return (
    <div className="flex flex-col gap-1">
      <div className="flex items-baseline justify-between text-sm">
        <span>{label}</span>
        <span className="font-numeric text-muted-foreground">
          <span className="font-semibold text-foreground">{Math.round(share * 100)}%</span>
        </span>
      </div>
      <div className="h-2 rounded-full bg-muted">
        <motion.div
          className="h-full rounded-full"
          style={{ background: color }}
          initial={false}
          animate={{ width: `${share * 100}%` }}
          transition={{ type: "spring", bounce: 0, duration: 0.45 }}
        />
      </div>
    </div>
  );
}

export function CourtExplorer({
  matchId,
  sides,
  players,
  shots,
  metricDefinitions,
  metrics,
}: {
  matchId: string;
  sides: [MatchSide, MatchSide];
  players: PlayerRef[];
  shots: ExplorerShot[];
  metricDefinitions: MetricDefinition[];
  metrics: MetricCell[];
}) {
  const router = useRouter();
  const pathname = usePathname();
  const params = useSearchParams();

  const teamSide = parseParam<SideId>(params.get("side"), ["A", "B"], "A");
  const { player, side, subject } = shotSubject(sides, players, params.get("player"), teamSide);
  const role = parseParam<RoleFilter>(params.get("role"), ["all", "serve", "return", "rally"], "all");
  const result = parseParam<ResultFilter>(params.get("result"), ["all", "in", "out", "net"], "all");
  const layer = parseParam<Layer>(params.get("layer"), ["landing", "contact"], "landing");
  const team = sides.find((s) => s.id === teamSide);
  if (!team) throw new Error(`side ${teamSide} is missing`);
  const label = player?.displayName ?? team.label;

  const [selected, setSelected] = useState<string | null>(null);

  const update = (key: string, value: string, defaults: string) => {
    const next = new URLSearchParams(params);
    if (value === defaults) next.delete(key);
    else next.set(key, value);
    if (key === "side") next.delete("player");
    setSelected(null);
    router.replace(`${pathname}?${next}`, { scroll: false });
  };

  const color = side === null ? "var(--primary)" : SIDE_COLOR[side];

  const filtered = shots.filter((s) => {
        if (!matchesSubject(subject, s.hitter.side, s.hitter.playerId)) return false;
        if (role !== "all" && s.role !== role) return false;
        if (result === "net" && !s.netFault) return false;
        if (result === "in" && s.landing?.practicalCall !== "in") return false;
        if (result === "out" && s.landing?.practicalCall !== "out") return false;
    return true;
  });

  const drawable = filtered.flatMap((shot) => {
    const position = layer === "landing" ? shot.landing : shot.contact;
    const rowSide = shot.hitter.side;
    return rowSide === null || position === null ? [] : [{ shot, position: facingUp(rowSide, position.x, position.y) }];
  });
  const orientationHolds = filtered.filter((s) => s.hitter.side === null).length;
  const netCount = filtered.filter((s) => s.netFault).length;
  const hiddenCount = filtered.length - drawable.length - orientationHolds;
  const ins = filtered.filter((s) => s.landing?.practicalCall === "in");
  const outs = filtered.filter((s) => s.landing?.practicalCall === "out");
  const estimatedLandings = filtered.filter((s) =>
    s.landing?.practicalSources.some((source) => source === "estimated_landing" || source === "nominal_line_call"),
  ).length;
  const depth: Record<DepthZone, number> = { short: 0, middle: 0, deep: 0 };
  for (const s of ins) if (s.landing) depth[depthZone(Math.abs(s.landing.y))] += 1;
  const speeds = filtered.map((s) => s.speedKmh).filter((v): v is number => v !== null);
  const clearances = filtered.map((s) => s.netClearanceM).filter((v): v is number => v !== null);
  const avg = (xs: number[]) => xs.reduce((a, b) => a + b, 0) / xs.length;
  const selectedShot = selected ? filtered.find((s) => s.id === selected) ?? null : null;
  const filterSelection = [
    label,
    role === "all" ? null : ROLE_LABEL[role],
    result === "all" ? null : RESULT_OPTIONS.find(([key]) => key === result)?.[1],
    layer === "contact" ? "打った場所" : null,
  ].filter(Boolean).join("・");

  return (
    <div className="grid gap-6 lg:grid-cols-[minmax(0,1fr)_22rem]">
      <div className="flex flex-col gap-4">
        <MobileFilters selection={filterSelection}>
          <div className="flex flex-wrap gap-4">
            <Segmented
              label="打ったペア"
              value={side}
              options={sides.map((s) => [s.id, <><SideChip side={s.id} className="size-4 text-[10px]" />{s.label}</>])}
              onChange={(v) => update("side", v, "A")}
            />
            <PlayerPicker players={players} value={player?.id ?? null} onChange={(id) => update("player", id ?? "", "")} />
          </div>
          <div className="flex flex-wrap gap-4">
            <Segmented label="打球の種類" value={role} options={ROLE_OPTIONS} onChange={(v) => update("role", v, "all")} />
            <Segmented label="結果" value={result} options={RESULT_OPTIONS} onChange={(v) => update("result", v, "all")} />
            <Segmented
              label="地図に出す位置"
              value={layer}
              options={[
                ["landing", "落ちた場所"],
                ["contact", "打った場所"],
              ]}
              onChange={(v) => update("layer", v, "landing")}
            />
          </div>
        </MobileFilters>

        <div className="relative overflow-hidden rounded-2xl border bg-court-apron">
          <div className="pointer-events-none absolute top-3 left-3 z-10 flex items-center gap-1.5 rounded-full bg-black/35 px-2.5 py-1 text-[11px] text-white backdrop-blur">
            <ArrowUp className="size-3" aria-hidden />
            {label}の打つ方向
          </div>
          <div className="mx-auto max-w-[30rem] pt-10">
            <CourtSvg title={`${label}の${layer === "landing" ? "着地点" : "打点"}`} half={layer === "landing" ? "far" : "full"}>
              <AnimatePresence initial={false}>
                {drawable.map(({ shot: s, position: p }) => {
                  const estimated = layer === "landing" ? s.landing?.source === "estimated" : s.hitter.status !== "confirmed";
                  return (
                    <motion.g
                      key={`${layer}-${s.id}`}
                      initial={{ opacity: 0 }}
                      animate={{ opacity: 1 }}
                      exit={{ opacity: 0 }}
                      transition={{ duration: 0.2 }}
                      onClick={() => setSelected(s.id === selected ? null : s.id)}
                      className="cursor-pointer"
                      role="button"
                      aria-label={`ポイント${s.pointIndex}の${s.index}球目`}
                    >
                      <circle cx={p.x} cy={p.y} r={0.6} fill="transparent" />
                      <ShotMark
                        x={p.x}
                        y={p.y}
                        color={color}
                        call={layer === "landing" ? (s.landing?.practicalCall ?? "unknown") : "contact"}
                        estimated={estimated}
                        dimmed={selected !== null && selected !== s.id}
                        r={selected === s.id ? 0.34 : 0.24}
                      />
                    </motion.g>
                  );
                })}
              </AnimatePresence>
            </CourtSvg>
          </div>
          <AnimatePresence>
            {selectedShot && (
              <motion.div
                initial={{ opacity: 0, y: 12 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0, y: 12 }}
                className="absolute inset-x-3 bottom-3 z-10 rounded-xl bg-card/95 p-3 shadow-lg backdrop-blur"
              >
                <div className="flex items-start justify-between gap-2">
                  <div className="text-sm">
                    <p className="font-medium">
                      ポイント{selectedShot.pointIndex}・{selectedShot.index}球目（{selectedShot.role ? ROLE_LABEL[selectedShot.role] : "役割不明"}）
                    </p>
                    <p className="text-xs text-muted-foreground">
                      {selectedShot.stroke ? STROKE_LABEL[selectedShot.stroke] : "打ち方不明"}
                      {selectedShot.hitter.displayName && ` ・ ${selectedShot.hitter.displayName}`}
                      {selectedShot.speedKmh !== null && ` ・ ${Math.round(selectedShot.speedKmh)} km/h`}
                      {selectedShot.netClearanceM !== null && ` ・ ネット上 ${selectedShot.netClearanceM.toFixed(2)} m`}
                    </p>
                  </div>
                  <button onClick={() => setSelected(null)} aria-label="閉じる" className="grid size-11 shrink-0 place-items-center rounded-md text-muted-foreground hover:bg-muted">
                    <X className="size-4" />
                  </button>
                </div>
                <MatchLink
                  href={`/matches/${matchId}/points?point=${selectedShot.pointId}`}
                  className="inline-flex min-h-11 items-center text-sm font-medium text-primary hover:underline"
                >
                  このポイントを見る →
                </MatchLink>
              </motion.div>
            )}
          </AnimatePresence>
        </div>
        <CourtOrientationNotice count={orientationHolds} />
        <div className="flex flex-wrap gap-x-4 gap-y-1.5 text-xs text-muted-foreground">
          <span className="flex items-center gap-1.5">
            <svg viewBox="-1 -1 2 2" className="size-3.5"><ShotMark x={0} y={0} r={0.6} color={color} call="in" estimated={false} /></svg>
            イン
          </span>
          <span className="flex items-center gap-1.5">
            <svg viewBox="-1 -1 2 2" className="size-3.5"><ShotMark x={0} y={0} r={0.6} color={color} call="in" estimated /></svg>
            位置は推定
          </span>
          <span className="flex items-center gap-1.5">
            <svg viewBox="-1 -1 2 2" className="size-3.5"><ShotMark x={0} y={0} r={0.5} color={color} call="out" estimated={false} /></svg>
            アウト
          </span>
          <span className="flex items-center gap-1.5">
            <svg viewBox="-1 -1 2 2" className="size-3.5"><ShotMark x={0} y={0} r={0.55} color={color} call="unknown" estimated={false} /></svg>
            イン・アウト不明
          </span>
          {layer === "contact" && (
            <span className="flex items-center gap-1.5">
              <svg viewBox="-1 -1 2 2" className="size-3.5"><ShotMark x={0} y={0} r={0.5} color={color} call="contact" estimated={false} /></svg>
              打った場所
            </span>
          )}
        </div>
      </div>

      <aside className="flex flex-col gap-4">
        <div className="rounded-2xl border bg-card p-5">
          <p className="text-xs text-muted-foreground">表示中の打球</p>
          <p className="font-numeric mt-1 text-3xl font-bold">
            {filtered.length}
            <span className="ml-1 text-sm font-normal text-muted-foreground">本</span>
          </p>
          <details className="mt-2 text-xs text-muted-foreground">
            <summary className="cursor-pointer">打球の内訳</summary>
            <p className="mt-1">イン {ins.length}本、アウト {outs.length}本、ネット {netCount}本。</p>
            {estimatedLandings > 0 && <p>着地やライン判定に推定を含む打球 {estimatedLandings}本。</p>}
            {hiddenCount > 0 && <p>図に出せる座標がない打球 {hiddenCount}本。</p>}
          </details>
        </div>

        <div className="flex flex-col gap-3 rounded-2xl border bg-card p-5">
          <p className="text-sm font-medium">入ったボールの深さ</p>
          {ins.length === 0 ? (
            <p className="text-xs text-muted-foreground">この条件で入ったボールはありません。</p>
          ) : (
            (["deep", "middle", "short"] as DepthZone[]).map((z) => (
              <Share key={z} label={DEPTH_LABEL[z]} count={depth[z]} total={ins.length} color={color} />
            ))
          )}
          <details className="text-[11px] text-muted-foreground">
            <summary className="cursor-pointer">集計の詳細</summary>
            <p>インと判定できた {ins.length}本を、ネットから相手のベースラインまでの3区分で集計。</p>
          </details>
        </div>

        <div className="grid grid-cols-2 gap-3">
          <div className="rounded-2xl border bg-card p-4">
            <p className="text-xs text-muted-foreground">平均の速さ</p>
            <p className="font-numeric mt-1 text-xl font-semibold">
              {speeds.length ? Math.round(avg(speeds)) : "—"}
              {speeds.length > 0 && <span className="ml-0.5 text-xs font-normal text-muted-foreground">km/h</span>}
            </p>
            <details className="mt-1 text-[11px] text-muted-foreground">
              <summary className="cursor-pointer">集計の詳細</summary>
              <p>{speeds.length}/{filtered.length}本で計測</p>
            </details>
          </div>
          <div className="rounded-2xl border bg-card p-4">
            <p className="text-xs text-muted-foreground">ネット上の高さ</p>
            <p className="font-numeric mt-1 text-xl font-semibold">
              {clearances.length ? avg(clearances).toFixed(2) : "—"}
              {clearances.length > 0 && <span className="ml-0.5 text-xs font-normal text-muted-foreground">m</span>}
            </p>
            <details className="mt-1 text-[11px] text-muted-foreground">
              <summary className="cursor-pointer">集計の詳細</summary>
              <p>{clearances.length}/{filtered.length}本で計測</p>
            </details>
          </div>
        </div>
        <CourtMetrics definitions={metricDefinitions} cells={metrics} subject={subject} side={side} />
      </aside>
    </div>
  );
}
