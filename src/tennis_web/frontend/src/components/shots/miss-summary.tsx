import type { ReactNode } from "react";

import { MetricDetails, MetricText, RatioTrack } from "@/components/metrics/metric-value";
import { SHOT_ERRORS, type ShotCell, type ShotCellSet, type ShotError } from "@/lib/contract/shot-analysis";
import { formatValue } from "@/lib/format";
import { cn } from "@/lib/utils";

const FEW_SHOTS = 10;

const ERROR_LABEL: Record<ShotError, string> = {
  net_error: "ネット",
  out_long: "バックアウト",
  out_wide: "サイドアウト",
  out_both: "バック＋サイド",
};

export function ShotRateDetails({ cell, children }: { cell: ShotCell; children?: ReactNode }) {
  const { value, evidence } = cell;
  const n = evidence.practical.denominator;
  return (
    <MetricDetails unit="ratio" value={value} evidence={evidence}>
      {n > 0 && n < FEW_SHOTS && <p>集計に使えた打球が{FEW_SHOTS}本未満です。比較するときは映像でも確かめてください。</p>}
      {children}
    </MetricDetails>
  );
}

export function MissSummary({ cells, color, className }: { cells: ShotCellSet; color: string; className?: string }) {
  const miss = cells.miss.value;
  return (
    <div className={cn("flex flex-col gap-2", className)}>
      <div className="flex items-baseline justify-between gap-2">
        <span className="shrink-0 text-xs text-muted-foreground">ミス率</span>
        <span className="font-numeric text-xl font-semibold"><MetricText cell={cells.miss} unit="ratio" /></span>
      </div>
      {miss.kind !== "unavailable" && <RatioTrack value={miss} color={color} />}
      <ShotRateDetails cell={cells.miss}>
        <dl aria-label="ミスの内訳" className="grid grid-cols-[1fr_auto] gap-x-2">
          {SHOT_ERRORS.map((error) => {
            const { value, evidence } = cells.errors[error];
            const strict = evidence.strictValue;
            return (
              <div key={error} className="col-span-2 grid grid-cols-subgrid">
                <dt>{ERROR_LABEL[error]}</dt>
                <dd className="text-right">
                  <MetricText cell={cells.errors[error]} unit="ratio" />
                  {value.kind !== "unavailable" && `（${evidence.practical.numerator}本）`}
                  {strict.kind === "interval" && ` 厳格な範囲 ${formatValue(strict.low, "ratio")}–${formatValue(strict.high, "ratio")}%`}
                </dd>
              </div>
            );
          })}
        </dl>
      </ShotRateDetails>
    </div>
  );
}
