"use client";

import { Bar, BarChart, CartesianGrid, LabelList, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";

import { SharedEstimateDetails } from "@/components/metrics/evidence-details";
import { EstimateMark, PRACTICAL_SOURCE_LABEL } from "@/components/metrics/metric-value";
import type { lossConflicts } from "@/lib/contract/statistics-copy";
import type { MatchSide, PointEndings as PointEndingsData, PracticalSource, TerminalCause } from "@/lib/contract/types";
import { CAUSE_LABEL } from "@/lib/format";

const LOSS_LABEL: Partial<Record<TerminalCause, string>> = {
  unreturned: "相手のボールを返せず",
  winner: "相手の決定打",
};

/** How each side lost its points, as counted by the backend. */
export function PointEndings({ sides, endings, conflicts }: {
  sides: [MatchSide, MatchSide];
  endings: PointEndingsData;
  conflicts: ReturnType<typeof lossConflicts>;
}) {
  const data = endings.causes.map((c) => ({
    cause: LOSS_LABEL[c.cause] ?? CAUSE_LABEL[c.cause],
    estimatedInputCount: c.estimatedInputCount,
    A: c.lost.A,
    B: c.lost.B,
    labelA: c.lost.A === null ? null : `${c.lost.A}${c.estimatedInputCount.A > 0 ? " 推定" : ""}`,
    labelB: c.lost.B === null ? null : `${c.lost.B}${c.estimatedInputCount.B > 0 ? " 推定" : ""}`,
  }));
  return (
    <section className="flex flex-col gap-4" aria-labelledby="endings-heading">
      <div>
        <h2 id="endings-heading" className="text-lg font-semibold">
          どうやって失点したか
        </h2>
        <details className="text-xs text-muted-foreground">
          <summary className="cursor-pointer">集計の詳細</summary>
          <p className="mt-1">確定集計で保留 {endings.excludedPoints}ポイント</p>
          {conflicts.total > 0 && (
            <>
              <div className="my-1 border-l-2 border-status-critical pl-2">
                <p className="font-semibold text-status-critical">矛盾による保留 {conflicts.total}ポイント</p>
                <ul>
                  {conflicts.byReason.map(([reason, count]) => <li key={reason}>{reason} {count}ポイント</li>)}
                </ul>
              </div>
              <p>その他の保留 {endings.excludedPoints - conflicts.total}ポイント</p>
            </>
          )}
          {sides.map((side) => {
            const evidence = endings.causes[0]?.practical[side.id];
            if (!evidence) return null;
            const sources = Object.entries(evidence.bySource) as [PracticalSource, number][];
            return (
              <p key={side.id}>
                {side.label}の集計対象 {evidence.denominator}ポイント
                {evidence.estimatedCount > 0 && (
                  <>（推定・自動判定 {evidence.estimatedCount}ポイント、{sources.map(([source, count]) => `${PRACTICAL_SOURCE_LABEL[source]} ${count}件`).join("、")}）</>
                )}
              </p>
            );
          })}
          <table className="mt-2 text-left [&_td]:pr-3 [&_th]:pr-3">
            <caption className="text-left">確定した失点</caption>
            <thead>
              <tr><th scope="col">原因</th>{sides.map((side) => <th key={side.id} scope="col">{side.label}</th>)}</tr>
            </thead>
            <tbody>
              {endings.causes.map((row) => (
                <tr key={row.cause}>
                  <th scope="row">{LOSS_LABEL[row.cause] ?? CAUSE_LABEL[row.cause]}</th>
                  {sides.map((side) => <td key={side.id}>{row.confirmedLost[side.id] ?? "—"}</td>)}
                </tr>
              ))}
            </tbody>
          </table>
          {sides.map(({ id, label }) => (
            <SharedEstimateDetails key={id} subject={label} cells={endings.causes.map((row) => ({
              label: LOSS_LABEL[row.cause] ?? CAUSE_LABEL[row.cause],
              estimatedInputCount: row.estimatedInputCount[id],
              estimatedInputBreakdown: row.estimatedInputBreakdown?.[id],
            }))} />
          ))}
        </details>
      </div>
      <div className="rounded-2xl border bg-card p-4 sm:p-5">
        <div className="h-80 w-full">
          <ResponsiveContainer>
            <BarChart data={data} layout="vertical" margin={{ left: 8, right: 48, top: 4, bottom: 4 }} barGap={2} barCategoryGap="22%">
              <CartesianGrid horizontal={false} stroke="var(--border)" />
              <XAxis type="number" allowDecimals={false} tickLine={false} axisLine={false} tick={{ fontSize: 11, fill: "var(--muted-foreground)" }} />
              <YAxis type="category" dataKey="cause" width={128} tickLine={false} axisLine={false} tick={{ fontSize: 12, fill: "var(--foreground)" }} />
              <Tooltip
                cursor={{ fill: "var(--muted)", opacity: 0.6 }}
                contentStyle={{ borderRadius: 10, border: "1px solid var(--border)", fontSize: 12 }}
                formatter={(v, name, item) => {
                  const side = sides.find((s) => s.id === name);
                  const count: number = side ? item.payload.estimatedInputCount[side.id] : 0;
                  return [<>{v}ポイント<EstimateMark count={count} /></>, side?.label ?? String(name)];
                }}
              />
              <Legend
                verticalAlign="top"
                align="right"
                height={28}
                iconType="circle"
                formatter={(name) => <span className="text-xs text-foreground">{sides.find((s) => s.id === name)?.label}</span>}
              />
              {(["A", "B"] as const).map((id) => (
                <Bar key={id} dataKey={id} fill={id === "A" ? "var(--side-a)" : "var(--side-b)"} radius={[0, 4, 4, 0]} maxBarSize={14}>
                  <LabelList dataKey={`label${id}`} position="right" style={{ fontSize: 11, fill: "var(--muted-foreground)" }} />
                </Bar>
              ))}
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>
    </section>
  );
}
