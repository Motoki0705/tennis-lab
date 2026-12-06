"use client";

import { Bar, BarChart, CartesianGrid, LabelList, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";

import type { MatchSide, PointEndings as PointEndingsData, TerminalCause } from "@/lib/contract/types";
import { CAUSE_LABEL } from "@/lib/format";

const LOSS_LABEL: Partial<Record<TerminalCause, string>> = {
  unreturned: "相手のボールを返せず",
  winner: "相手の決定打",
};

/** How each side lost its points, as counted by the backend. */
export function PointEndings({ sides, endings }: { sides: [MatchSide, MatchSide]; endings: PointEndingsData }) {
  const data = endings.causes.map((c) => ({
    cause: LOSS_LABEL[c.cause] ?? CAUSE_LABEL[c.cause],
    A: c.lost.A,
    B: c.lost.B,
  }));
  const unknown = endings.excludedPoints;
  return (
    <section className="flex flex-col gap-4" aria-labelledby="endings-heading">
      <div>
        <h2 id="endings-heading" className="text-lg font-semibold">
          どうやって失点したか
        </h2>
        <details className="text-xs text-muted-foreground">
          <summary className="cursor-pointer">集計の詳細</summary>
          <p className="mt-1">勝敗と終わり方を確認できた失点を集計しました。判定保留 {unknown}ポイント。</p>
        </details>
      </div>
      <div className="rounded-2xl border bg-card p-4 sm:p-5">
        <div className="h-80 w-full">
          <ResponsiveContainer>
            <BarChart data={data} layout="vertical" margin={{ left: 8, right: 28, top: 4, bottom: 4 }} barGap={2} barCategoryGap="22%">
              <CartesianGrid horizontal={false} stroke="var(--border)" />
              <XAxis type="number" allowDecimals={false} tickLine={false} axisLine={false} tick={{ fontSize: 11, fill: "var(--muted-foreground)" }} />
              <YAxis type="category" dataKey="cause" width={128} tickLine={false} axisLine={false} tick={{ fontSize: 12, fill: "var(--foreground)" }} />
              <Tooltip
                cursor={{ fill: "var(--muted)", opacity: 0.6 }}
                contentStyle={{ borderRadius: 10, border: "1px solid var(--border)", fontSize: 12 }}
                formatter={(v, name) => [`${v}ポイント`, sides.find((s) => s.id === name)?.label ?? String(name)]}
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
                  <LabelList dataKey={id} position="right" style={{ fontSize: 11, fill: "var(--muted-foreground)" }} />
                </Bar>
              ))}
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>
    </section>
  );
}
