import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import { RatioTrack } from "@/components/metrics/metric-value";
import { ValueKindBadge, ValueKindLegend, type KindHelp } from "@/components/metrics/value-kind";
import { ratePopulation, SHOT_ERRORS, type RatePopulation, type ShotCell, type ShotCellSet } from "@/lib/contract/shot-analysis";
import type { MetricValue, ShotAnalysisRow } from "@/lib/contract/types";
import { formatValue, metricText } from "@/lib/format";
import { cn } from "@/lib/utils";

/** Below this many shots with a counted result, a comparison is not stated as a difference. */
export const FEW_SHOTS = 10;

/** What the kinds mean on the shot screens, where every value counts shots, not points. */
export const SHOT_KIND_HELP: KindHelp = {
  confirmed: "人が確認した結果や測った値だけで、この条件の打球をすべて数えた値です。",
  reference: "自動判定や推定を含むか、保留の打球を除いて計算した値です。保留の打球を含めると変わる可能性があります。",
  interval:
    "保留の打球の結果しだいで動く幅です。片方の結果しか確かめられない打球（次の打球が続いた、など）を保留にしていて、下限はそれらがどれもミスでなかった場合、上限はすべてミスだった場合です。",
  unavailable: "この条件では計算に使える打球がないため、出せません。",
};

export function ShotKindBadge({ kind, compact, className }: { kind: MetricValue["kind"]; compact?: boolean; className?: string }) {
  return <ValueKindBadge kind={kind} help={SHOT_KIND_HELP} compact={compact} className={className} />;
}

export function ShotKindLegend() {
  return <ValueKindLegend help={SHOT_KIND_HELP} />;
}

/** Shots with a counted result behind a rate, or null when there is no value. */
export function knownResults(value: MetricValue): number | null {
  return value.kind === "unavailable" ? null : value.denominator;
}

export function FewShotsBadge({ value, className }: { value: MetricValue; className?: string }) {
  const known = knownResults(value);
  if (known === null || known >= FEW_SHOTS) return null;
  return (
    <Tooltip>
      <TooltipTrigger asChild>
        <span
          tabIndex={0}
          className={cn(
            "inline-flex items-center rounded-full bg-amber-100 px-2 py-0.5 text-[11px] leading-none font-medium whitespace-nowrap text-amber-900",
            className,
          )}
        >
          少数
        </span>
      </TooltipTrigger>
      <TooltipContent className="max-w-60">
        結果を数えた打球が{FEW_SHOTS}本未満です。ほかとの差は偶然の範囲かもしれないので、決めつけずに映像で確かめてください。
      </TooltipContent>
    </Tooltip>
  );
}

/** "結果あり 7本（ミス 2・イン 5）" and "／保留 9本", or that the condition has no shots. */
function rateCountParts(population: RatePopulation, shots: number): string[] {
  if (shots === 0) return ["この条件の打球はありません"];
  const { counted, errors, held } = population;
  return [`結果あり ${counted}本（ミス ${errors}・イン ${counted - errors}）`, `／保留 ${held}本`];
}

export function rateCountsText(population: RatePopulation, shots: number): string {
  return rateCountParts(population, shots).join("");
}

/** The counts as text that wraps only between its parts. */
function CountParts({ parts }: { parts: string[] }) {
  return parts.map((part) => (
    <span key={part} className="inline-block whitespace-nowrap">
      {part}
    </span>
  ));
}

/** The population of a rate in one line, for the places that compare rates. */
export function RateCounts({ cell, rows, className }: { cell: ShotCell; rows: ShotAnalysisRow[]; className?: string }) {
  return (
    <span className={cn("font-numeric block text-xs font-normal text-muted-foreground", className)}>
      <CountParts parts={rateCountParts(ratePopulation(cell, rows), rows.length)} />
    </span>
  );
}

const ERROR_LABEL: Record<(typeof SHOT_ERRORS)[number], string> = {
  net_error: "ネット",
  out_long: "バックアウト",
  out_wide: "サイドアウト",
  out_both: "バック＋サイド",
};

/** A thin 0–100% bar in ink: filled for a value, a band for a range. */
function ShareBar({ value }: { value: MetricValue }) {
  if (value.kind === "unavailable") return <div className="h-1 rounded-full bg-muted" aria-hidden />;
  const [low, high] = value.kind === "interval" ? [value.low, value.high] : [0, value.value];
  return (
    <div className="relative h-1 rounded-full bg-muted" aria-hidden>
      <div
        className={cn("absolute inset-y-0 rounded-full bg-foreground", value.kind === "confirmed" ? "opacity-70" : "opacity-40")}
        style={{ left: `${low * 100}%`, width: `${Math.max((high - low) * 100, value.kind === "interval" ? 1 : 0)}%` }}
      />
    </div>
  );
}

/**
 * Miss rate with its kind and population, and the four kinds of miss below it
 * on the same 0–100% scale, each with its own kind and count. `rows` are the
 * shots under the same side and condition.
 */
export function MissSummary({ cells, rows, color, className }: { cells: ShotCellSet; rows: ShotAnalysisRow[]; color: string; className?: string }) {
  const miss = cells.miss.value;
  const population = ratePopulation(cells.miss, rows);
  return (
    <div className={cn("flex flex-col gap-2", className)}>
      <div className="flex items-baseline justify-between gap-2">
        <span className="shrink-0 text-xs text-muted-foreground">ミス率</span>
        <span className="flex flex-wrap items-center justify-end gap-1.5">
          <span className={cn("font-numeric text-xl font-semibold", miss.kind === "unavailable" && "text-sm font-normal text-muted-foreground")}>
            {metricText(miss, "ratio")}
          </span>
          <ShotKindBadge kind={miss.kind} />
          <FewShotsBadge value={miss} />
        </span>
      </div>
      {miss.kind !== "unavailable" && <RatioTrack value={miss} color={color} />}
      <div className="flex flex-col gap-0.5 text-[11px] leading-snug text-muted-foreground">
        <p className="font-numeric">
          <CountParts parts={rateCountParts(population, rows.length)} />
        </p>
        {population.uncertain !== null && population.uncertain > 0 && (
          <p>ほかに、打ったペアやエリアが決まらず、この条件に入るかわからない打球が {population.uncertain}本あります</p>
        )}
        {miss.kind === "interval" && miss.reference !== null && <p>数えた分だけなら {formatValue(miss.reference, "ratio")}%</p>}
      </div>
      {/* In a narrow card the bars take their own line under each kind of miss. */}
      <dl className="@container flex flex-col gap-1" aria-label={`ミスの内訳（結果あり ${population.counted}本のうち）`}>
        {SHOT_ERRORS.map((error) => {
          const cell = cells.errors[error];
          return (
            <div
              key={error}
              className="grid grid-cols-[minmax(0,1fr)_auto] items-center gap-x-2 gap-y-0.5 text-xs @[17rem]:grid-cols-[4.75rem_minmax(0,1fr)_auto]"
            >
              <dt className="truncate text-muted-foreground">{ERROR_LABEL[error]}</dt>
              <div className="order-last col-span-2 @[17rem]:order-none @[17rem]:col-span-1">
                <ShareBar value={cell.value} />
              </div>
              <dd className="font-numeric flex items-center justify-end gap-1 text-right whitespace-nowrap tabular-nums">
                <span>{metricText(cell.value, "ratio")}</span>
                {cell.value.kind !== "unavailable" && <span className="w-7 text-[10px] text-muted-foreground">{cell.evidence.numerator}本</span>}
                <ShotKindBadge kind={cell.value.kind} compact />
              </dd>
            </div>
          );
        })}
      </dl>
    </div>
  );
}
