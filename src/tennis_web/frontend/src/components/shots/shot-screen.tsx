"use client";

import { usePathname, useRouter, useSearchParams } from "next/navigation";

import { parseParam, Segmented } from "@/components/controls/segmented";
import { PlayerPicker } from "@/components/controls/player-picker";
import { SideChip } from "@/components/match/side-chip";
import { playerSide, playerSubject } from "@/lib/contract/metric-subject";
import { practicalOutcomeGroup, reasonLabel, rowsUnder, type ShotMetricTable, type ShotOutcomeGroup } from "@/lib/contract/shot-analysis";
import type { MatchSide, PlayerRef, ShotAnalysisCoverage, ShotAnalysisRow, SideId } from "@/lib/contract/types";
import { ShotMark } from "@/components/court/shot-mark";

/** What the stroke and zone screens receive from the server. */
export interface ShotScreenData {
  matchId: string;
  sides: [MatchSide, MatchSide];
  players: PlayerRef[];
  table: ShotMetricTable;
  shots: ShotAnalysisRow[];
  coverage: ShotAnalysisCoverage;
  /** Point number by point ID, for the shot list. */
  pointIndex: Record<string, number>;
}

/** Search parameters of a shot screen; defaults are left out of the URL. */
export function useShotParams(data: ShotScreenData) {
  const router = useRouter();
  const pathname = usePathname();
  const params = useSearchParams();
  const player = data.players.find(({ id }) => id === params.get("player"));
  const side = playerSide(data.sides, player?.id ?? null) ?? parseParam<SideId>(params.get("side"), ["A", "B"], "A");
  const subject = player ? playerSubject(player.id) : side;
  const label = player?.displayName ?? data.sides.find(({ id }) => id === side)?.label ?? side;
  const set = (updates: Record<string, string | null>) => {
    const next = new URLSearchParams(params);
    for (const [key, value] of Object.entries(updates)) {
      if (value === null) next.delete(key);
      else next.set(key, value);
    }
    const query = next.toString();
    router.replace(query ? `${pathname}?${query}` : pathname, { scroll: false });
  };
  return { params, side, set, subject, label, player, rows: rowsUnder(data.shots, subject, {}), cells: data.table[subject] };
}

export function ShotSubjectPicker({ data, selection }: { data: ShotScreenData; selection: ReturnType<typeof useShotParams> }) {
  const { side, set, player } = selection;
  return (
    <div className="flex flex-wrap items-end gap-3">
      <Segmented
        label="打ったペア"
        value={side}
        options={data.sides.map((s) => [s.id, <><SideChip side={s.id} className="size-4 text-[10px]" />{s.label}</>])}
        onChange={(value) => set({ side: value === "A" ? null : value, player: null, shot: null })}
      />
      <PlayerPicker players={data.players} value={player?.id ?? null} onChange={(playerId) => {
        const nextSide = playerSide(data.sides, playerId) ?? side;
        set({ side: nextSide === "A" ? null : nextSide, player: playerId, shot: null });
      }} />
    </div>
  );
}

function reasons(counts: Record<string, number>): string {
  return Object.entries(counts)
    .filter(([, n]) => n > 0)
    .sort((a, b) => b[1] - a[1])
    .map(([code, n]) => `${reasonLabel(code)} ${n}本`)
    .join("・");
}

/**
 * Shots whose hitting pair is unresolved or contradictory. The aggregates and
 * the API's side filter leave them out of both pairs, and so do the screens.
 */
export function unattributedShots(shots: ShotAnalysisRow[]): number {
  return shots.filter((r) => r.hitter.side === null).length;
}

/** A shot the court cannot place: no contact, landing or path, for example because the court end of its pair is unresolved. */
export function isUnplaced(row: ShotAnalysisRow): boolean {
  return row.contact === null && row.landing === null && row.trajectory === null;
}

export function unplacedShots(shots: ShotAnalysisRow[]): number {
  return shots.filter(isUnplaced).length;
}

/** Match-wide population of the analysis, both sides together, as the API reports it. */
export function MatchCoverage({ coverage, unattributed, children }: { coverage: ShotAnalysisCoverage; unattributed: number; children?: React.ReactNode }) {
  const excluded = Object.fromEntries(Object.entries(coverage.excludedByReason).filter(([code]) => code !== "serve_attempt"));
  const serves = coverage.excludedByReason.serve_attempt ?? 0;
  return (
    <details className="group rounded-xl border bg-card/60 px-4 py-2.5 text-xs text-muted-foreground">
      <summary className="cursor-pointer font-medium text-foreground">試合全体のデータの範囲（両ペア）</summary>
      <dl className="mt-2 grid gap-x-4 gap-y-1 sm:grid-cols-[auto_minmax(0,1fr)]">
        <dt>分析した打球</dt>
        <dd className="text-foreground">{coverage.analyzedShots}本（サーブ {serves}本と、下の「分析から外した打球」は含めません）</dd>
        <dt>種類がわからない</dt>
        <dd>
          {coverage.unknownStroke}本{coverage.unknownStroke > 0 && `（${reasons(coverage.unknownStrokeByReason)}）`}
          。分析から外した打球も含めて数えています
        </dd>
        <dt>センターボレー</dt>
        <dd>{coverage.volleyCenter}本（5種類の比較には入れず、エリア別には入れます）</dd>
        <dt>厳格なエリア判定で保留</dt>
        <dd>{reasons(coverage.zoneMissingByReason) || "0本"}</dd>
        <dt>打ったペアがわからない</dt>
        <dd>{unattributed}本（どちらのペアにも入れていません）</dd>
        {Object.keys(excluded).length > 0 && (
          <>
            <dt>分析から外した打球</dt>
            <dd>{reasons(excluded)}</dd>
          </>
        )}
      </dl>
      {children}
    </details>
  );
}

/** Legend for the marks on the shot courts. */
export function ShotCourtLegend({ color, trajectory, contact }: { color: string; trajectory: boolean; contact: boolean }) {
  const mark = (node: React.ReactNode, text: string) => (
    <span className="flex items-center gap-1.5">
      <svg viewBox="-1 -1 2 2" className="size-3.5" aria-hidden>
        {node}
      </svg>
      {text}
    </span>
  );
  return (
    <details className="text-xs text-muted-foreground">
      <summary className="cursor-pointer">コート図の凡例</summary>
      <div className="mt-2 flex flex-wrap gap-x-4 gap-y-1.5">
      {mark(<ShotMark x={0} y={0} r={0.6} color={color} call="in" estimated={false} />, "イン")}
      {mark(<ShotMark x={0} y={0} r={0.5} color={color} call="out" estimated={false} />, "ミス（アウト・ネット）")}
      {mark(<ShotMark x={0} y={0} r={0.55} color={color} call="unknown" estimated={false} />, "ミス率に数えない")}
      {mark(<ShotMark x={0} y={0} r={0.6} color={color} call="in" estimated />, "着地点は推定")}
      {contact && mark(<ShotMark x={0} y={0} r={0.5} color={color} call="contact" estimated={false} />, "打った場所")}
      {trajectory && (
        <span className="flex items-center gap-1.5">
          <svg viewBox="0 0 20 8" className="h-2 w-5" aria-hidden>
            <path d="M1 7 Q10 -3 19 7" fill="none" stroke={color} strokeWidth={1.6} />
          </svg>
          ボールの通り道（上から見た形）
        </span>
      )}
      </div>
    </details>
  );
}

export type ResultFilter = ShotOutcomeGroup | "all";
const RESULTS: readonly ResultFilter[] = ["all", "miss", "legal", "unresolved"];
const RESULT_LABEL: Record<ResultFilter, string> = { all: "すべて", miss: "ミス", legal: "イン", unresolved: "数えない" };

/**
 * The `result` search parameter: a display filter for the court and the list,
 * not a statistic. It groups shots as the miss rate counts them, so the counts
 * match the rate's population.
 */
export function readResultFilter(params: Pick<URLSearchParams, "get">): ResultFilter {
  return parseParam<ResultFilter>(params.get("result"), RESULTS, "all");
}

export function filterByResult(rows: ShotAnalysisRow[], result: ResultFilter): ShotAnalysisRow[] {
  return result === "all" ? rows : rows.filter((r) => practicalOutcomeGroup(r.practicalOutcome) === result);
}

export function ResultPicker({ value, onChange }: { value: ResultFilter; onChange: (v: ResultFilter) => void }) {
  return (
    <Segmented
      label="コート図と一覧に出す打球"
      value={value}
      options={RESULTS.map((r) => [r, RESULT_LABEL[r]])}
      onChange={onChange}
    />
  );
}
