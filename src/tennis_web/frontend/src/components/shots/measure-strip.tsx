import { ValueKindBadge } from "@/components/metrics/value-kind";
import type { MetricValue } from "@/lib/contract/types";
import { metricText } from "@/lib/format";
import { cn } from "@/lib/utils";

/** Shared axis of a measure, so every strip on a screen uses the same scale. */
export type MeasureDomain = { min: number; max: number };

/** Rounds the measured values out to a shared axis; null when nothing was measured. */
export function measureDomain(values: (number | null)[], step: number, floor?: number): MeasureDomain | null {
  const measured = values.filter((v): v is number => v !== null);
  if (measured.length === 0) return null;
  const min = Math.floor(Math.min(...measured) / step) * step;
  const max = Math.ceil(Math.max(...measured) / step) * step;
  return { min: floor === undefined ? min : Math.min(floor, min), max: max === min ? max + step : max };
}

/** Population behind a mean, in words; `shots` is the number of rows under the same condition. */
function measureFootnote(value: MetricValue, shots: number): string {
  switch (value.kind) {
    case "unavailable":
      return shots === 0 ? "この条件の打球はありません" : `測れた打球がありません（この条件の打球 ${shots}本）`;
    case "confirmed":
      return `${value.denominator ?? "?"}本の平均`;
    case "reference":
      return `測れた${value.denominator}本の平均・保留 ${value.unresolved}本`;
    case "interval":
      return `測れた${value.denominator}本・保留 ${value.unresolved}本`;
  }
}

/**
 * A mean from the metric cell beside the individual shots it summarises, as a
 * strip of dots on a shared axis. The dots are the rows on screen; the number
 * is the stored statistic.
 */
export function MeasureStrip({
  label,
  unit,
  value,
  samples,
  domain,
  color,
}: {
  label: string;
  unit: "kmh" | "m";
  value: MetricValue;
  samples: (number | null)[];
  domain: MeasureDomain | null;
  color: string;
}) {
  const measured = samples.filter((v): v is number => v !== null);
  const at = (v: number) => (domain ? ((v - domain.min) / (domain.max - domain.min)) * 100 : 0);
  const center = value.kind === "confirmed" || value.kind === "reference" ? value.value : null;
  return (
    <div className="flex flex-col gap-1">
      <div className="flex items-baseline justify-between gap-2">
        <span className="text-xs text-muted-foreground">{label}</span>
        <span className="flex items-center gap-1.5">
          <span className={cn("font-numeric text-sm font-semibold", value.kind === "unavailable" && "font-normal text-muted-foreground")}>
            {metricText(value, unit)}
          </span>
          <ValueKindBadge kind={value.kind} />
        </span>
      </div>
      {domain && measured.length > 0 && (
        <div className="grid grid-cols-[auto_minmax(0,1fr)_auto] items-center gap-1.5" aria-hidden>
          <span className="font-numeric text-[10px] text-muted-foreground tabular-nums">{domain.min}</span>
          <div className="relative h-4">
            <div className="absolute inset-x-0 top-1/2 h-px bg-border" />
            {measured.map((v, i) => (
              <span
                key={i}
                className="absolute top-1/2 size-1.5 -translate-x-1/2 -translate-y-1/2 rounded-full opacity-50"
                style={{ left: `${at(v)}%`, background: color }}
              />
            ))}
            {center !== null && (
              <span
                className="absolute top-0 h-4 w-0.5 -translate-x-1/2 rounded-full bg-foreground ring-2 ring-card"
                style={{ left: `${at(center)}%` }}
              />
            )}
          </div>
          <span className="font-numeric text-[10px] text-muted-foreground tabular-nums">
            {domain.max}
            {unit === "kmh" ? " km/h" : " m"}
          </span>
        </div>
      )}
      <p className="text-[11px] leading-snug text-muted-foreground">{measureFootnote(value, samples.length)}</p>
    </div>
  );
}
