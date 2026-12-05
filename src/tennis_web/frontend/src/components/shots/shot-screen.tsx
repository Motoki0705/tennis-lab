"use client";

import { usePathname, useRouter, useSearchParams } from "next/navigation";

import { parseParam, Segmented } from "@/components/controls/segmented";
import { SideChip } from "@/components/match/side-chip";
import { reasonLabel, shotOutcomeGroup, type ShotMetricTable, type ShotOutcomeGroup } from "@/lib/contract/shot-analysis";
import type { MatchSide, ShotAnalysisCoverage, ShotAnalysisRow, SideId } from "@/lib/contract/types";
import { ShotMark } from "@/components/court/shot-mark";

/** What the stroke and zone screens receive from the server. */
export interface ShotScreenData {
  matchId: string;
  sides: [MatchSide, MatchSide];
  table: ShotMetricTable;
  shots: ShotAnalysisRow[];
  coverage: ShotAnalysisCoverage;
  /** Point number by point ID, for the shot list. */
  pointIndex: Record<string, number>;
  playerNames: Record<string, string>;
}

/** Search parameters of a shot screen; defaults are left out of the URL. */
export function useShotParams() {
  const router = useRouter();
  const pathname = usePathname();
  const params = useSearchParams();
  const side = parseParam<SideId>(params.get("side"), ["A", "B"], "A");
  const set = (updates: Record<string, string | null>) => {
    const next = new URLSearchParams(params);
    for (const [key, value] of Object.entries(updates)) {
      if (value === null) next.delete(key);
      else next.set(key, value);
    }
    const query = next.toString();
    router.replace(query ? `${pathname}?${query}` : pathname, { scroll: false });
  };
  return { params, side, set };
}

export function SidePicker({ sides, side, onChange }: { sides: [MatchSide, MatchSide]; side: SideId; onChange: (side: SideId) => void }) {
  return (
    <Segmented
      label="打ったペア"
      value={side}
      options={sides.map((s) => [s.id, <><SideChip side={s.id} className="size-4 text-[10px]" />{s.label}</>])}
      onChange={onChange}
    />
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
export function MatchCoverage({ coverage, unattributed }: { coverage: ShotAnalysisCoverage; unattributed: number }) {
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
        <dt>エリアがわからない</dt>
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
    </details>
  );
}

/** The groups of shots in the footnotes, and the shots the filter and the marks leave uncounted. */
export function HeldNote() {
  return (
    <p className="text-[11px] leading-snug text-muted-foreground">
      率の下の本数は、その条件の打球を4つに分けたものです。「結果あり」はミス率の母数に入れた打球、「範囲に使った」は片方の結果しか確かめられない打球や着地点が見えない打球で、範囲の上限・下限はこの打球の結果しだいで決まります。「保留」はそのほかに母数へ入れられなかった打球（結果がわからない、打った瞬間が確かでない）、「所属未確定」はエリアや打ったペアが決まらず、その条件に入るかわからない打球です。コート図の印と絞り込みの「数えない」は、範囲に使った打球と保留の打球を合わせたものです。球速・打点の高さの点は図に出せる打球で、平均に採用した本数は点の下に書きます。コート上の位置が出せない打球も、球速や高さを測れていれば平均に入ります。
    </p>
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
    <div className="flex flex-wrap gap-x-4 gap-y-1.5 text-xs text-muted-foreground">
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
  return result === "all" ? rows : rows.filter((r) => shotOutcomeGroup(r.outcome) === result);
}

export function ResultPicker({ rows, value, onChange }: { rows: ShotAnalysisRow[]; value: ResultFilter; onChange: (v: ResultFilter) => void }) {
  return (
    <Segmented
      label="コート図と一覧に出す打球"
      value={value}
      options={RESULTS.map((r): [ResultFilter, React.ReactNode] => [
        r,
        <>
          {RESULT_LABEL[r]}
          <span className="font-numeric text-xs text-muted-foreground">{filterByResult(rows, r).length}</span>
        </>,
      ])}
      onChange={onChange}
    />
  );
}
