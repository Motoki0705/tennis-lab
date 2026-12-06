import type { ReactNode } from "react";

import type { MetricCell, MetricDefinition, MetricEvidence, MetricUnit, MetricValue, PracticalSource, SideId } from "@/lib/contract/types";
import { formatValue, SIDE_COLOR, UNIT_SUFFIX } from "@/lib/format";
import { cn } from "@/lib/utils";

export const PRACTICAL_SOURCE_LABEL: Record<PracticalSource, string> = {
  outcome_dependent: "ラリーの継続や終了から判定",
  inferred_winner: "勝敗の推定",
  most_likely_path: "最も確からしい得点の流れ",
  observed_landing: "観測した着地点から判定",
  estimated_landing: "推定した着地点から判定",
  nominal_line_call: "代表着地点でライン判定",
  nearest_bin: "代表座標でエリア割当",
  estimated_measurement: "測定値の推定",
};

export function MetricNumber({ def, value, className }: { def: MetricDefinition; value: MetricValue; className?: string }) {
  if (value.kind === "unavailable") {
    return <span className={cn("text-sm text-muted-foreground", className)}>—</span>;
  }
  return (
    <span className={cn("font-numeric text-xl font-semibold", className)}>
      {formatValue(value.value, def.unit)}
      <span className="ml-0.5 text-xs font-normal text-muted-foreground">{UNIT_SUFFIX[def.unit]}</span>
    </span>
  );
}

export function RatioTrack({ value, color, className }: { value: MetricValue; color: string; className?: string }) {
  return (
    <div className={cn("relative h-2 w-full rounded-full bg-muted", className)} aria-hidden>
      {value.kind !== "unavailable" && (
        <div className="absolute inset-y-0 left-0 rounded-full" style={{ width: `${value.value * 100}%`, background: color }} />
      )}
    </div>
  );
}

export function MetricDetails({
  value, evidence, unit, children,
}: {
  value: MetricValue;
  evidence: MetricEvidence | null;
  unit: MetricUnit;
  children?: ReactNode;
}) {
  const practical = evidence?.practical;
  const strict = evidence?.strictValue;
  const denominator = practical?.denominator ?? (value.kind === "unavailable" ? null : value.denominator);
  const numerator = value.kind === "unavailable" ? null : value.numerator;
  const unknown = practical?.unknownCount ?? (value.kind === "reference" ? value.unresolved : 0);
  const sources = practical ? Object.entries(practical.bySource) as [PracticalSource, number][] : [];
  return (
    <details className="text-[11px] leading-relaxed text-muted-foreground">
      <summary className="cursor-pointer">集計の詳細</summary>
      <div className="mt-1 space-y-1">
        {value.kind === "unavailable" ? (
          <p>この条件で集計できる観測がありません。</p>
        ) : value.kind === "reference" ? (
          <p>推定や一部の観測を使った参考値です。</p>
        ) : null}
        {denominator !== null && (
          <p>{denominator}件から計算{unit === "ratio" && numerator !== null && `（該当 ${numerator}件）`}</p>
        )}
        {unknown > 0 && <p>集計保留 {unknown}件</p>}
        {practical && practical.estimatedCount > 0 && (
          <>
            <p>推定・自動判定を使った観測 {practical.estimatedCount}件（{sources.map(([source, count]) => `${PRACTICAL_SOURCE_LABEL[source]} ${count}件`).join("、")}）</p>
            {sources.reduce((sum, [, count]) => sum + count, 0) > practical.estimatedCount && (
              <p>複数の根拠を使った観測は、根拠ごとに件数へ含めています。</p>
            )}
          </>
        )}
        {evidence?.winnerSource === "projects_json" && <p>厳格な集計の勝敗は人手確定</p>}
        {strict?.kind === "interval" && (
          <p>厳格な集計の範囲 {formatValue(strict.low, unit)}–{formatValue(strict.high, unit)}{UNIT_SUFFIX[unit]}（採用 {strict.denominator}件）</p>
        )}
        {strict && practical && strict.kind !== "interval" && (
          <p>厳格な集計 {strict.kind === "unavailable" ? "算出不可" :
            `${formatValue(strict.value, unit)}${UNIT_SUFFIX[unit]}（採用 ${strict.denominator ?? 0}件）`}</p>
        )}
        {children}
      </div>
    </details>
  );
}

export function MetricSideValue({ def, cell, side }: { def: MetricDefinition; cell: MetricCell; side: SideId | null }) {
  const { value, evidence } = cell;
  return (
    <div className="flex min-w-0 flex-col gap-1.5">
      <MetricNumber def={def} value={value} />
      {def.unit === "ratio" && value.kind !== "unavailable" && <RatioTrack value={value} color={side === null ? "var(--primary)" : SIDE_COLOR[side]} />}
      <MetricDetails unit={def.unit} value={value} evidence={evidence} />
    </div>
  );
}
