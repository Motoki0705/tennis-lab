import type { ReactNode } from "react";

import { SideChip } from "@/components/match/side-chip";
import { reasonLabels } from "@/lib/contract/statistics-copy";
import type { MetricCell, MetricDefinition, MetricEvidence, MetricUnit, MetricValue, PracticalSource, SideId } from "@/lib/contract/types";
import { formatValue, metricText, SIDE_COLOR, UNIT_SUFFIX } from "@/lib/format";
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
  policy_relax: "方針で採用した予測",
  measured_estimate: "精度を測定した推定",
  unverified_estimate: "精度が未検証の推定",
};

export function EstimateMark({ count }: { count: number }) {
  if (count < 1) return null;
  const label = `推定で補った入力 ${count}件`;
  return (
    <span role="img" aria-label={label} title={label}
      className="ml-1 inline-flex rounded bg-violet-100 px-1.5 py-0.5 align-middle text-[11px] leading-4 font-semibold whitespace-nowrap text-violet-900">
      推定
    </span>
  );
}

export function MetricText({ cell, unit }: { cell: Pick<MetricCell, "value" | "evidence">; unit: MetricUnit }) {
  return <>{metricText(cell.value, unit)}<EstimateMark count={cell.evidence?.estimatedInputCount ?? 0} /></>;
}

function MetricNumber({ unit, value }: { unit: MetricUnit; value: MetricValue }) {
  if (value.kind === "unavailable") {
    return <span className="text-xs text-muted-foreground">算出不可</span>;
  }
  return (
    <span className="font-numeric text-xl font-semibold">
      {formatValue(value.value, unit)}
      <span className="ml-0.5 text-xs font-normal text-muted-foreground">{UNIT_SUFFIX[unit]}</span>
    </span>
  );
}

export function RatioTrack({ value, color, className }: { value: MetricValue; color: string; className?: string }) {
  return (
    <span className={cn("relative block h-2 w-full rounded-full bg-muted", className)} aria-hidden>
      {value.kind !== "unavailable" && (
        <span className="absolute inset-y-0 left-0 rounded-full" style={{ width: `${value.value * 100}%`, background: color }} />
      )}
    </span>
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
  return (
    <details className="text-xs leading-relaxed text-muted-foreground">
      <summary className="min-h-11 cursor-pointer content-center font-medium">集計の詳細</summary>
      <MetricEvidenceDetails value={value} evidence={evidence} unit={unit}>
        {children}
      </MetricEvidenceDetails>
    </details>
  );
}

export function MetricEvidenceDetails({
  value, evidence, unit, children,
}: {
  value: MetricValue;
  evidence: MetricEvidence | null;
  unit: MetricUnit;
  children?: ReactNode;
}) {
  const practical = evidence?.practical;
  const strict = evidence?.strictValue;
  const denominator = value.kind === "unavailable" ? null : practical?.denominator ?? value.denominator;
  const numerator = value.kind === "unavailable" ? null : value.numerator;
  const unknown = practical?.unknownCount ?? (value.kind === "reference" ? value.unresolved : 0);
  const sources = practical ? Object.entries(practical.bySource) as [PracticalSource, number][] : [];
  return (
    <div className="space-y-1 text-xs leading-relaxed text-muted-foreground">
      {value.kind === "unavailable" ? (
        <ul className="list-disc space-y-1 pl-4">
          {reasonLabels(value.reason).map((label) => <li key={label}>{label}</li>)}
        </ul>
      ) : value.kind === "reference" ? (
        <p>推定や一部の観測を使った参考値です。</p>
      ) : null}
      {denominator !== null && (
        <p>{denominator}件から計算{unit === "ratio" && numerator !== null && `（該当 ${numerator}件）`}</p>
      )}
      {unknown > 0 && <p>集計保留 {unknown}件</p>}
      {evidence && evidence.estimatedInputCount > 0 && <p>推定で補った入力 {evidence.estimatedInputCount}件</p>}
      {practical && practical.estimatedCount > 0 && (
        <>
          <p>推定・自動判定を使った観測 {practical.estimatedCount}件（{sources.map(([source, count]) => `${PRACTICAL_SOURCE_LABEL[source]} ${count}件`).join("、")}）</p>
          {sources.reduce((sum, [, count]) => sum + count, 0) > practical.estimatedCount && (
            <p>複数の根拠を使った観測は、根拠ごとに件数へ含めています。</p>
          )}
        </>
      )}
      {evidence?.winnerSource === "projects_json" && <p>厳格な集計の勝敗は人手確定</p>}
      {evidence?.winnerSource === "match_sequence" && <p>得点の流れから勝敗を推定</p>}
      {strict?.kind === "interval" && (
        <p>厳格な集計の範囲 {formatValue(strict.low, unit)}–{formatValue(strict.high, unit)}{UNIT_SUFFIX[unit]}（採用 {strict.denominator}件）</p>
      )}
      {strict && practical && strict.kind !== "interval" && (
        <p>厳格な集計 {strict.kind === "unavailable" ? "算出不可" :
          `${formatValue(strict.value, unit)}${UNIT_SUFFIX[unit]}（採用 ${strict.denominator ?? 0}件）`}</p>
      )}
      {children}
    </div>
  );
}

export function MetricSideValue({ def, cell, side }: { def: MetricDefinition; cell: MetricCell; side: SideId | null }) {
  const { value } = cell;
  return (
    <span className="flex min-w-0 flex-col gap-1.5">
      <span className="flex min-h-7 flex-wrap items-baseline gap-x-2">
        {side !== null && <SideChip side={side} className="size-4 self-center text-[10px] sm:hidden" />}
        {side !== null && <span className="sr-only">ペア{side}</span>}
        <MetricNumber unit={def.unit} value={value} />
        <EstimateMark count={cell.evidence?.estimatedInputCount ?? 0} />
        {value.kind === "reference" && <span className="text-xs text-muted-foreground">参考</span>}
      </span>
      {def.unit === "ratio" && value.kind !== "unavailable" && <RatioTrack value={value} color={side === null ? "var(--primary)" : SIDE_COLOR[side]} />}
    </span>
  );
}
