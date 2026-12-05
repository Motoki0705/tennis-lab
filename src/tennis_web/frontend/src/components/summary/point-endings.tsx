"use client";

import { Bar, BarChart, CartesianGrid, LabelList, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";

import type { MatchSide, Point, TerminalCause } from "@/lib/contract/types";
import { CAUSE_LABEL } from "@/lib/format";

const LOSS_CAUSES: TerminalCause[] = ["net_error", "out_long", "out_wide", "double_fault", "unreturned", "winner"];
const LOSS_LABEL: Partial<Record<TerminalCause, string>> = {
  unreturned: "相手のボールを返せず",
  winner: "相手の決定打",
};

/** How each side lost its points, counted over points with a known winner. */
export function PointEndings({ sides, points }: { sides: [MatchSide, MatchSide]; points: Point[] }) {
  const known = points.filter((p) => p.winner && p.terminalCause !== "unknown");
  const unknown = points.length - known.length;
  const data = LOSS_CAUSES.map((cause) => ({
    cause: LOSS_LABEL[cause] ?? CAUSE_LABEL[cause],
    A: known.filter((p) => p.terminalCause === cause && p.winner?.side === "B").length,
    B: known.filter((p) => p.terminalCause === cause && p.winner?.side === "A").length,
  }));
  return (
    <section className="flex flex-col gap-4" aria-labelledby="endings-heading">
      <div>
        <h2 id="endings-heading" className="text-lg font-semibold">
          どうやって失点したか
        </h2>
        <p className="text-sm text-muted-foreground">
          失点の原因をペアごとに数えました。終わり方がわからない{unknown}ポイントは含みません。
        </p>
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
