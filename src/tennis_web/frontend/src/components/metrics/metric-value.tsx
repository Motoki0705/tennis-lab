import type { MetricDefinition, MetricValue, SideId } from "@/lib/contract/types";
import { formatValue, SIDE_COLOR, UNIT_SUFFIX } from "@/lib/format";
import { cn } from "@/lib/utils";
import { ValueKindBadge } from "./value-kind";

/** The headline number of a metric, worded by its kind. */
export function MetricNumber({ def, value, className }: { def: MetricDefinition; value: MetricValue; className?: string }) {
  const unit = UNIT_SUFFIX[def.unit];
  if (value.kind === "unavailable") {
    return <span className={cn("text-sm text-muted-foreground", className)}>—</span>;
  }
  if (value.kind === "interval") {
    return (
      <span className={cn("font-numeric text-xl font-semibold", className)}>
        {formatValue(value.low, def.unit)}
        <span className="mx-0.5 text-muted-foreground">–</span>
        {formatValue(value.high, def.unit)}
        <span className="ml-0.5 text-xs font-normal text-muted-foreground">{unit}</span>
      </span>
    );
  }
  return (
    <span className={cn("font-numeric text-xl font-semibold", value.kind === "reference" && "text-foreground/80", className)}>
      {formatValue(value.value, def.unit)}
      <span className="ml-0.5 text-xs font-normal text-muted-foreground">{unit}</span>
    </span>
  );
}

/** A 0–100% track: a filled bar for confirmed, a hollow marker for reference, a band for an interval. */
export function RatioTrack({ value, color, className }: { value: MetricValue; color: string; className?: string }) {
  return (
    <div className={cn("relative h-2 w-full rounded-full bg-muted", className)} aria-hidden>
      {value.kind === "confirmed" && (
        <div className="absolute inset-y-0 left-0 rounded-full" style={{ width: `${value.value * 100}%`, background: color }} />
      )}
      {value.kind === "reference" && (
        <>
          <div
            className="absolute inset-y-0 left-0 rounded-full opacity-35"
            style={{ width: `${value.value * 100}%`, background: color }}
          />
          <div
            className="absolute top-1/2 size-3 -translate-x-1/2 -translate-y-1/2 rounded-full border-2 bg-card"
            style={{ left: `${value.value * 100}%`, borderColor: color }}
          />
        </>
      )}
      {value.kind === "interval" && (
        <>
          <div
            className="absolute inset-y-[-2px] rounded-full opacity-45"
            style={{
              left: `${value.low * 100}%`,
              width: `${Math.max((value.high - value.low) * 100, 1)}%`,
              background: `repeating-linear-gradient(135deg, ${color} 0 3px, transparent 3px 6px)`,
              outline: `1.5px solid ${color}`,
            }}
          />
          {value.reference !== null && (
            <div
              className="absolute top-1/2 h-3.5 w-1 -translate-x-1/2 -translate-y-1/2 rounded-full ring-2 ring-card"
              style={{ left: `${value.reference * 100}%`, background: color }}
            />
          )}
        </>
      )}
    </div>
  );
}

/** Population and gaps behind a value, in words. */
export function MetricFootnote({ def, value }: { def: MetricDefinition; value: MetricValue }) {
  let text: string;
  switch (value.kind) {
    case "unavailable":
      text = value.reason;
      break;
    case "interval":
      text = `${value.denominator}ポイント中、勝敗不明 ${value.unresolved}${value.reference !== null ? `・わかった分だけなら ${formatValue(value.reference, def.unit)}${UNIT_SUFFIX[def.unit]}` : ""}`;
      break;
    case "reference":
      text =
        def.unit === "ratio" && value.numerator !== null
          ? `${value.denominator}本中 ${value.numerator}本・読み取れず ${value.unresolved}`
          : `${value.denominator}件から計算・読み取れず ${value.unresolved}`;
      break;
    case "confirmed":
      text =
        value.denominator === null
          ? "すべて読み取れています"
          : value.numerator === null
            ? `${value.denominator}件から計算`
            : `${value.denominator}本中 ${value.numerator}本`;
      break;
  }
  return <p className="text-[11px] leading-snug text-muted-foreground">{text}</p>;
}

export function MetricSideValue({ def, value, side }: { def: MetricDefinition; value: MetricValue; side: SideId }) {
  return (
    <div className="flex min-w-0 flex-col gap-1.5">
      <div className="flex items-center justify-between gap-2">
        <MetricNumber def={def} value={value} />
        <ValueKindBadge kind={value.kind} />
      </div>
      {def.unit === "ratio" && value.kind !== "unavailable" && <RatioTrack value={value} color={SIDE_COLOR[side]} />}
      <MetricFootnote def={def} value={value} />
    </div>
  );
}
