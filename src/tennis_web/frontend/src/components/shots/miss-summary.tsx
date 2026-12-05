import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import { RatioTrack } from "@/components/metrics/metric-value";
import { ValueKindBadge, ValueKindLegend, type KindHelp } from "@/components/metrics/value-kind";
import { ratePopulation, SHOT_ERRORS, type RatePopulation, type ShotCell, type ShotCellSet, type ShotError } from "@/lib/contract/shot-analysis";
import type { MetricValue, ShotAnalysisRow } from "@/lib/contract/types";
import { formatValue, metricText } from "@/lib/format";
import { cn } from "@/lib/utils";

/** Below this many shots with a counted result, a comparison is not stated as a difference. */
export const FEW_SHOTS = 10;

const ERROR_LABEL: Record<ShotError, string> = {
  net_error: "ネット",
  out_long: "バックアウト",
  out_wide: "サイドアウト",
  out_both: "バック＋サイド",
};

/** A kind of miss in a sentence. */
const ERROR_NAME: Record<ShotError, string> = {
  net_error: "ネット",
  out_long: "バックアウト",
  out_wide: "サイドアウト",
  out_both: "バック＋サイドアウト",
};

const RANGE_OF = "「範囲に使った」打球の結果しだいで動く幅です。範囲に使ったのは、片方の結果しか確かめられない打球（次の打球が続いた、など）と、着地点が見えずミスかどうか決まらない打球です。";
const RANGE_LEFT_OUT = "そのほかの保留と所属未確定の打球は、範囲にも入れていません。";
const MISS_RANGE = "ミス率の下限はそれらがどれもミスでなかった場合、上限はすべてミスだった場合です。";
const ERROR_RANGE = "ネット・アウトの内訳では、下限はそれらが1本もその種類のミスでなかった場合、上限はすべてその種類のミスだった場合です。";

/**
 * What the kinds mean on the shot screens, where every value counts shots,
 * not points. The legend explains a range of the miss rate and of each kind of
 * miss; a badge explains the range of its own rate (`MISS_RATE_KIND_HELP`,
 * `errorKindHelp`).
 */
export const SHOT_KIND_HELP: KindHelp = {
  confirmed: "人が確認した結果や測った値だけで、この条件の打球をすべて数えた値です。",
  reference: "自動判定や推定を含むか、保留の打球を除いて計算した値です。保留の打球を含めると変わる可能性があります。",
  interval: `${RANGE_OF}${MISS_RANGE}${ERROR_RANGE}${RANGE_LEFT_OUT}`,
  unavailable: "この条件では計算に使える打球がないため、出せません。",
};

/** The kinds of the miss rate and the means: a range runs from no miss among the ranged shots to all misses. */
export const MISS_RATE_KIND_HELP: KindHelp = {
  ...SHOT_KIND_HELP,
  interval: `${RANGE_OF}下限はそれらがどれもミスでなかった場合、上限はすべてミスだった場合です。${RANGE_LEFT_OUT}`,
};

/**
 * The kinds of one kind of miss: its range runs from none of the ranged shots
 * being that miss to all of them being it. A ranged shot that is another miss
 * leaves this rate at its lower end.
 */
export function errorKindHelp(error: ShotError): KindHelp {
  const name = ERROR_NAME[error];
  return {
    ...SHOT_KIND_HELP,
    interval: `${RANGE_OF}下限はそれらが1本も${name}でなかった場合、上限はすべて${name}だった場合です。${RANGE_LEFT_OUT}`,
  };
}

/**
 * The kind of a value on the shot screens. Inside a control, pass
 * `focusable={false}`: the badge then has no tab stop, and the legend outside
 * explains it.
 */
export function ShotKindBadge({
  kind,
  compact,
  focusable,
  help = MISS_RATE_KIND_HELP,
  className,
}: {
  kind: MetricValue["kind"];
  compact?: boolean;
  focusable?: boolean;
  /** What the kinds mean for this value; a kind of miss passes `errorKindHelp`. */
  help?: KindHelp;
  className?: string;
}) {
  return <ValueKindBadge kind={kind} help={help} compact={compact} focusable={focusable} className={className} />;
}

export function ShotKindLegend() {
  return <ValueKindLegend help={SHOT_KIND_HELP} />;
}

/** Shots with a counted result behind a rate, or null when there is no value. */
export function knownResults(value: MetricValue): number | null {
  return value.kind === "unavailable" ? null : value.denominator;
}

const FEW_SHOTS_HELP = `結果を数えた打球が${FEW_SHOTS}本未満です。ほかとの差は偶然の範囲かもしれないので、決めつけずに映像で確かめてください。`;

/** "少数" beside a rate with few counted results. Inside a control, pass `focusable={false}` and explain it with `FewShotsNote` outside. */
export function FewShotsBadge({ value, focusable = true, className }: { value: MetricValue; focusable?: boolean; className?: string }) {
  const known = knownResults(value);
  if (known === null || known >= FEW_SHOTS) return null;
  const badge = (
    <span
      tabIndex={focusable ? 0 : undefined}
      className={cn(
        "inline-flex items-center rounded-full bg-amber-100 px-2 py-0.5 text-[11px] leading-none font-medium whitespace-nowrap text-amber-900",
        className,
      )}
    >
      少数
    </span>
  );
  if (!focusable) return badge;
  return (
    <Tooltip>
      <TooltipTrigger asChild>{badge}</TooltipTrigger>
      <TooltipContent className="max-w-60">{FEW_SHOTS_HELP}</TooltipContent>
    </Tooltip>
  );
}

/** The meaning of "少数", for lists whose badges cannot take the focus. */
export function FewShotsNote({ className }: { className?: string }) {
  return <p className={cn("text-[11px] leading-snug text-muted-foreground", className)}>「少数」: {FEW_SHOTS_HELP}</p>;
}

/**
 * The four groups of a rate's shots as parts that each stay on one line:
 * "結果あり 27本（ミス 1・イン 26）", "／範囲に使った 5本", "／保留 2本",
 * "／所属未確定 20本". Empty groups are left out; with no shot at all, the
 * condition has none.
 */
function rateCountParts({ counted, errors, ranged, held, uncertain }: RatePopulation): string[] {
  if (counted + ranged + held + uncertain === 0) return ["この条件の打球はありません"];
  return [
    `結果あり ${counted}本（ミス ${errors}・イン ${counted - errors}）`,
    ...(ranged > 0 ? [`／範囲に使った ${ranged}本`] : []),
    ...(held > 0 ? [`／保留 ${held}本`] : []),
    ...(uncertain > 0 ? [`／所属未確定 ${uncertain}本`] : []),
  ];
}

export function rateCountsText(population: RatePopulation): string {
  return rateCountParts(population).join("");
}

/** Text that wraps only between its parts. */
export function CountParts({ parts }: { parts: string[] }) {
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
      <CountParts parts={rateCountParts(ratePopulation(cell, rows))} />
    </span>
  );
}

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
 * on the same 0–100% scale, each with its own kind and the count of its rows.
 * `rows` are the shots under the same side and condition. The four kinds count
 * the same shots as the miss rate (the row check makes sure), so their range
 * moves with the same ranged shots: from none of them being that kind of miss
 * to all of them.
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
          <CountParts parts={rateCountParts(population)} />
        </p>
        {miss.kind === "interval" && (
          <p className="font-numeric">
            <CountParts
              parts={[
                `範囲に使った${population.ranged}本が`,
                `すべてインなら ${formatValue(miss.low, "ratio")}%、`,
                `すべてミスなら ${formatValue(miss.high, "ratio")}%`,
              ]}
            />
          </p>
        )}
      </div>
      <p className="text-[11px] leading-snug text-muted-foreground">
        <CountParts
          parts={[
            `内訳: 結果あり ${population.counted}本のうち`,
            ...(population.ranged > 0
              ? [`・範囲は同じ${population.ranged}本が`, "1本もその種類でなければ下限、", "すべてその種類なら上限"]
              : []),
          ]}
        />
      </p>
      {/* In a narrow card the bars take their own line under each kind of miss. */}
      <dl className="@container flex flex-col gap-1" aria-label={`ミスの内訳（結果あり ${population.counted}本のうち）`}>
        {SHOT_ERRORS.map((error) => {
          const cell = cells.errors[error];
          const { errors } = ratePopulation(cell, rows, [error]);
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
                {cell.value.kind !== "unavailable" && <span className="w-7 text-[10px] text-muted-foreground">{errors}本</span>}
                <ShotKindBadge kind={cell.value.kind} compact help={errorKindHelp(error)} />
              </dd>
            </div>
          );
        })}
      </dl>
    </div>
  );
}
