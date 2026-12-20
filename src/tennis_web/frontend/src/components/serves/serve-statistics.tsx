import { EstimateDetails, HoldReasons } from "@/components/metrics/evidence-details";
import { EstimateMark, MetricText, PRACTICAL_SOURCE_LABEL } from "@/components/metrics/metric-value";
import type { ServeMetric, ServeMetricGroup } from "@/lib/contract/serve-analysis";
import type { MetricUnit, PracticalSource } from "@/lib/contract/types";
import { formatValue, SERVE_COURSE_LABEL, STROKE_LABEL } from "@/lib/format";
import type { ServeAnalysisItem } from "@/lib/viz3d/adapters";
import { groupServes, serveCellKey, SERVE_GRID, SERVE_OUTCOME_LABEL, SERVE_SIDE_LABEL } from "@/lib/viz3d/serves";

import { ServeList } from "./serve-list";

function MetricDetails({ label, metric, unit, sources, matchId }: {
  label: string;
  metric: ServeMetric;
  unit: MetricUnit;
  sources: readonly ServeAnalysisItem[];
  matchId: string;
}) {
  const { value, evidence } = metric;
  const { denominator, numerator, unknownCount, bySource } = evidence.practical;
  const estimates = (Object.entries(bySource) as [PracticalSource, number][])
    .map(([source, count]) => `${PRACTICAL_SOURCE_LABEL[source]} ${count}本`);
  return (
    <div className="border-t py-1.5">
      <dt className="text-muted-foreground">{label}</dt>
      <dd>
        <span className="font-medium tabular-nums"><MetricText cell={metric} unit={unit} /></span>
        {value.kind === "reference" && "（参考）"}
        <span className="block break-words text-muted-foreground">
          {unit === "ratio" ? `${denominator}本中 ${numerator}本` : `集計に使用 ${denominator}本`}
          {unknownCount > 0 && ` ・ 保留 ${unknownCount}本`}
        </span>
        {estimates.length > 0 && <span className="block text-muted-foreground">{estimates.join("、")}</span>}
        <EstimateDetails evidence={evidence} />
        {(evidence.unknownCount > 0 || denominator !== evidence.denominator || numerator !== evidence.numerator) && (
          <span className="block text-muted-foreground">
            厳格な集計 {evidence.denominator}本{unit === "ratio" && `中 ${evidence.numerator}本`}
            {evidence.unknownCount > 0 && `（保留 ${evidence.unknownCount}本）`}
          </span>
        )}
        <HoldReasons counts={evidence.unknownByReason} excluded={evidence.excludedByReason} unit="本" />
        {sources.length > 0 && (
          <details className="mt-1">
            <summary className="cursor-pointer py-1 font-medium text-primary">
              {unit === "kmh" ? "平均球速に含まれるサーブ" : `${label}のサーブ`}
            </summary>
            <ServeList matchId={matchId} serves={sources} />
          </details>
        )}
      </dd>
    </div>
  );
}

function Speed({ metric }: { metric: ServeMetric }) {
  const { value } = metric;
  const scalar = value.kind === "unavailable" ? null : value.value;
  return (
    <div>
      <p className="text-xs text-muted-foreground">平均球速</p>
      <p className="font-numeric text-xl font-semibold tabular-nums sm:text-2xl">
        {scalar === null ? "—" : <>{formatValue(scalar, "kmh")} <span className="text-xs font-normal text-muted-foreground">km/h</span></>}
        <EstimateMark count={metric.evidence.estimatedInputCount} />
      </p>
    </div>
  );
}

export function ServeStatistics({ matchId, groups, serves }: {
  matchId: string;
  groups: ServeMetricGroup[] | null;
  serves: readonly ServeAnalysisItem[];
}) {
  const { cells } = groupServes(serves);
  return (
    <section aria-labelledby="serve-statistics-heading" className="flex flex-col gap-2">
      <div>
        <h3 id="serve-statistics-heading" className="text-base font-semibold">サイドと得失点で比べる</h3>
        <p className="text-sm text-muted-foreground">
          得失点はサーブしたペアから見た結果です。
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
          // Speed and type use an admitted result. Course uses the admitted landing.
          const counted = rows.filter(({ result }) => result === "in" || result === "fault");
          return (
            <article key={key} className="flex min-w-0 flex-col gap-2 rounded-xl border bg-card p-3 sm:p-4">
              <h4 className="text-sm font-semibold">{SERVE_SIDE_LABEL[serveSide]}・{SERVE_OUTCOME_LABEL[outcome]}</h4>
              {group && <Speed metric={group.speed} />}
              <details className="text-xs">
                <summary className="cursor-pointer font-medium">コース・打ち方・根拠</summary>
                <p className="mt-2 flex flex-wrap gap-x-2 text-muted-foreground tabular-nums">
                  <span>第1 {first}本</span><span>第2 {second}本</span>{unknown > 0 && <span>番号不明 {unknown}本</span>}
                </p>
                <p className="mt-1 text-muted-foreground">記録本数はレットを含みます。指標は第1・第2を合わせた値です。</p>
                {group && (
                  <dl className="mt-2">
                    <MetricDetails label="平均球速" metric={group.speed} unit="kmh" matchId={matchId} sources={counted.filter((row) => row.speedKmh !== null)} />
                    {group.breakdown.map(({ course, type, metric }) => (
                      <MetricDetails
                        key={course ?? type}
                        label={course ? SERVE_COURSE_LABEL[course] : STROKE_LABEL[type]}
                        metric={metric}
                        unit="ratio"
                        matchId={matchId}
                        sources={course ? rows.filter((row) => row.practicalCourse === course) : counted.filter((row) => row.serveType === type)}
                      />
                    ))}
                  </dl>
                )}
                {rows.length > 0 && (
                  <details className="border-t pt-1">
                    <summary className="cursor-pointer py-1 font-medium text-primary">記録されたサーブ</summary>
                    <ServeList matchId={matchId} serves={rows} />
                  </details>
                )}
              </details>
            </article>
          );
        })}
      </div>
    </section>
  );
}
