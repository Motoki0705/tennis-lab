import { KIND_META } from "@/components/metrics/value-kind";
import type { ServeMetric, ServeMetricGroup } from "@/lib/contract/serve-analysis";
import type { MetricUnit } from "@/lib/contract/types";
import { formatValue, metricText, SERVE_COURSE_LABEL, serveReasonLabel, STROKE_LABEL } from "@/lib/format";
import { groupServes, serveCellKey, SERVE_GRID, SERVE_OUTCOME_LABEL, SERVE_SIDE_LABEL, type ServeItem } from "@/lib/viz3d/serves";

function MetricDetails({ label, metric, unit }: { label: string; metric: ServeMetric; unit: MetricUnit }) {
  const { value, evidence } = metric;
  const { denominator, numerator, unknownCount, unknownByReason } = evidence;
  const reasons = Object.entries(unknownByReason).map(([reason, count]) => `${serveReasonLabel(reason)} ${count}本`);
  return (
    <div className="border-t py-1.5">
      <dt className="text-muted-foreground">{label}</dt>
      <dd>
        <span className="font-medium tabular-nums">{metricText(value, unit)}</span>（{KIND_META[value.kind].label}）
        <span className="block break-words text-muted-foreground">
          {unit === "ratio" ? `${denominator}本中 ${numerator}本` : `集計に使用 ${denominator}本`}
          {unknownCount > 0 && ` ・ 保留 ${unknownCount}本`}
          {reasons.length > 0 && `（${reasons.join("、")}）`}
        </span>
      </dd>
    </div>
  );
}

function Speed({ metric }: { metric: ServeMetric }) {
  const { value } = metric;
  const scalar = value.kind === "unavailable" ? null : value.kind === "interval" ? value.reference : value.value;
  return (
    <div>
      <p className="text-xs text-muted-foreground">平均球速{value.kind === "reference" ? "（参考）" : value.kind === "interval" ? "（範囲推定）" : ""}</p>
      <p className="font-numeric text-xl font-semibold tabular-nums sm:text-2xl">
        {scalar === null ? "—" : <>{formatValue(scalar, "kmh")} <span className="text-xs font-normal text-muted-foreground">km/h</span></>}
      </p>
    </div>
  );
}

export function ServeStatistics({ groups, serves }: { groups: ServeMetricGroup[] | null; serves: readonly ServeItem[] }) {
  const { cells } = groupServes(serves);
  return (
    <section aria-labelledby="serve-statistics-heading" className="flex flex-col gap-2">
      <div>
        <h3 id="serve-statistics-heading" className="text-base font-semibold">サイドと得失点で比べる</h3>
        <p className="text-sm text-muted-foreground">
          得失点はサーブしたペアから見た結果です。集計は第1・第2を合わせた値で、記録本数にはレットも含みます。
        </p>
      </div>
      {groups === null && <p className="rounded-xl border border-dashed p-3 text-sm text-muted-foreground">この試合のサーブ指標はまだ集計されていません。</p>}
      <div className="grid grid-cols-2 items-start gap-2 sm:gap-3 xl:grid-cols-4">
        {SERVE_GRID.map(({ serveSide, outcome }) => {
          const key = serveCellKey(serveSide, outcome);
          const rows = cells[key];
          const first = rows.filter((row) => row.serveNumber === 1).length;
          const second = rows.filter((row) => row.serveNumber === 2).length;
          const unknown = rows.length - first - second;
          const group = groups?.find((group) => group.serveSide === serveSide && group.outcome === outcome);
          return (
            <article key={key} className="flex min-w-0 flex-col gap-2 rounded-xl border bg-card p-3 sm:p-4">
              <h4 className="text-sm font-semibold">{SERVE_SIDE_LABEL[serveSide]}・{SERVE_OUTCOME_LABEL[outcome]}</h4>
              {group && <Speed metric={group.speed} />}
              <p className="flex flex-wrap gap-x-2 text-xs text-muted-foreground tabular-nums">
                <span>第1 {first}本</span><span>第2 {second}本</span>{unknown > 0 && <span>番号不明 {unknown}本</span>}
              </p>
              {group && (
                <details className="text-xs">
                  <summary className="cursor-pointer font-medium">コース・打ち方・根拠</summary>
                  <dl className="mt-2">
                    <MetricDetails label="平均球速" metric={group.speed} unit="kmh" />
                    {group.breakdown.map(({ course, type, metric }) => (
                      <MetricDetails key={course ?? type} label={course ? SERVE_COURSE_LABEL[course] : STROKE_LABEL[type]} metric={metric} unit="ratio" />
                    ))}
                  </dl>
                </details>
              )}
            </article>
          );
        })}
      </div>
    </section>
  );
}
