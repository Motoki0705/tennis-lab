import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import { RatioTrack } from "@/components/metrics/metric-value";
import { KIND_META, ValueKindBadge } from "@/components/metrics/value-kind";
import { SHOT_ERRORS, type ShotCellSet } from "@/lib/contract/shot-analysis";
import type { MetricValue } from "@/lib/contract/types";
import { formatValue, metricText } from "@/lib/format";
import { cn } from "@/lib/utils";

/** Below this many shots with a known result, a comparison is not stated as a difference. */
export const FEW_SHOTS = 10;

/**
 * Shots with a counted result behind a rate, or null when there is no value.
 * In every kind the denominator counts them; `unresolved` counts the held ones.
 */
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
        結果がわかった打球が{FEW_SHOTS}本未満です。ほかとの差は偶然の範囲かもしれないので、決めつけずに映像で確かめてください。
      </TooltipContent>
    </Tooltip>
  );
}

/**
 * Population behind a rate, in words. `shots` is the number of rows under the
 * same condition; it explains a missing value by counts, because the API's
 * reason codes for these cells also name every population left out.
 */
export function rateFootnote(value: MetricValue, shots: number): string {
  switch (value.kind) {
    case "unavailable":
      return shots === 0 ? "この条件の打球はありません" : `結果を数えられる打球がありません（この条件の打球 ${shots}本）`;
    case "confirmed":
      return value.denominator === null ? "すべて結果がわかっています" : `${value.denominator}本中 ${value.numerator ?? "?"}本`;
    case "reference":
      return `結果を数えた${value.denominator}本中 ${value.numerator ?? "?"}本・保留 ${value.unresolved}本`;
    case "interval":
      return `結果を数えた${value.denominator}本・保留 ${value.unresolved}本${
        value.reference !== null ? `・数えた分だけなら ${formatValue(value.reference, "ratio")}%` : ""
      }`;
  }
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

/** Miss rate with its kind and population, and the four kinds of miss below it on the same 0–100% scale. */
export function MissSummary({ cells, shots, color, className }: { cells: ShotCellSet; shots: number; color: string; className?: string }) {
  return (
    <div className={cn("flex flex-col gap-2", className)}>
      <div className="flex items-baseline justify-between gap-2">
        <span className="shrink-0 text-xs text-muted-foreground">ミス率</span>
        <span className="flex flex-wrap items-center justify-end gap-1.5">
          <span className={cn("font-numeric text-xl font-semibold", cells.miss.kind === "unavailable" && "text-sm font-normal text-muted-foreground")}>
            {metricText(cells.miss, "ratio")}
          </span>
          <ValueKindBadge kind={cells.miss.kind} />
          <FewShotsBadge value={cells.miss} />
        </span>
      </div>
      {cells.miss.kind !== "unavailable" && <RatioTrack value={cells.miss} color={color} />}
      <p className="text-[11px] leading-snug text-muted-foreground">{rateFootnote(cells.miss, shots)}</p>
      <dl className="flex flex-col gap-1">
        {SHOT_ERRORS.map((error) => {
          const value = cells.errors[error];
          return (
            <div key={error} className="grid grid-cols-[5.25rem_minmax(0,1fr)_auto] items-center gap-2 text-xs">
              <dt className="truncate text-muted-foreground">{ERROR_LABEL[error]}</dt>
              <ShareBar value={value} />
              <dd className="font-numeric text-right tabular-nums">
                {metricText(value, "ratio")}
                {value.kind !== cells.miss.kind && value.kind !== "unavailable" && (
                  <span className="ml-1 text-[10px] text-muted-foreground">（{KIND_META[value.kind].label}）</span>
                )}
              </dd>
            </div>
          );
        })}
      </dl>
    </div>
  );
}
