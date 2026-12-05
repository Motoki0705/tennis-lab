import { meanPopulation, type ShotCell } from "@/lib/contract/shot-analysis";
import { metricText } from "@/lib/format";
import { cn } from "@/lib/utils";
import { ShotKindBadge } from "./miss-summary";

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

/**
 * What the dots and the mean each count, in parts that each stay on one line.
 * The contract does not say which rows a mean adopted, so the dots are every
 * measured row and the two counts are stated side by side.
 */
function footnoteParts(cell: ShotCell, samples: (number | null)[]): string[] {
  const shots = samples.length;
  if (shots === 0) return ["この条件の打球はありません"];
  const { measured, adopted, held } = meanPopulation(cell, samples);
  if (measured === 0) return [`測れた打球がありません`, `（この条件の打球 ${shots}本）`];
  if (cell.value.kind === "unavailable") return [`測れた打球は${measured}本ありますが、`, "平均に使える打球はありません"];
  return [`点: 測れた${measured}本`, `／平均: 採用${adopted}本`, ...(held === 0 ? [] : [`・保留 ${held}本`])];
}

/** The footnote of a mean as one string; `samples` are the measurements of the rows under the condition. */
export function measureFootnote(cell: ShotCell, samples: (number | null)[]): string {
  return footnoteParts(cell, samples).join("");
}

/**
 * A mean from the metric cell beside the individual shots it summarises, as a
 * strip of dots on a shared axis. The dots are the measured rows on screen; the
 * number is the stored statistic, and the footnote says how many of the dots it
 * adopted.
 */
export function MeasureStrip({
  label,
  unit,
  cell,
  samples,
  domain,
  color,
}: {
  label: string;
  unit: "kmh" | "m";
  cell: ShotCell;
  samples: (number | null)[];
  domain: MeasureDomain | null;
  color: string;
}) {
  const { value } = cell;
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
          <ShotKindBadge kind={value.kind} />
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
      <p className="text-[11px] leading-snug text-muted-foreground">
        {footnoteParts(cell, samples).map((part) => (
          <span key={part} className="inline-block whitespace-nowrap">
            {part}
          </span>
        ))}
      </p>
    </div>
  );
}
