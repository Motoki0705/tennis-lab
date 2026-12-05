"use client";

import { useMemo, useState } from "react";

import type { CourtSide } from "@/lib/viz3d/side";
import type { MissingCount } from "@/lib/viz3d/missing";
import { OUTCOME_CATEGORIES } from "@/lib/viz3d/outcome";
import type { TrajectoryItem } from "@/lib/viz3d/trajectories";

import { Segmented } from "../controls";
import { TrajectoryView } from "../trajectory-view";
import { LabSection } from "./lab-section";
import { useOpenPoint } from "./open-point";

type Data = Record<CourtSide | "unknown", { items: TrajectoryItem[]; missing: MissingCount[] }>;
const COUNTS = [
  { id: "30", label: "30本" },
  { id: "100", label: "100本" },
  { id: "all", label: "すべて" },
] as const;

export function TrajectoryLab({ data, sideLabels }: { data: Data; sideLabels: Record<CourtSide, string> }) {
  const openPoint = useOpenPoint();
  const [side, setSide] = useState<"A" | "B" | "both">("A");
  const [count, setCount] = useState<(typeof COUNTS)[number]["id"]>("100");
  const { items, missing } = useMemo(() => {
    // "両方" also includes shots whose hitter is not resolved.
    const sides: (CourtSide | "unknown")[] = side === "both" ? ["A", "B", "unknown"] : [side];
    const all = sides.flatMap((s) => data[s].items);
    const merged = new Map<string, number>();
    for (const s of sides) for (const m of data[s].missing) merged.set(m.reason, (merged.get(m.reason) ?? 0) + m.count);
    return {
      items: count === "all" ? all : all.slice(0, Number(count)),
      missing: count === "all" ? [...merged].map(([reason, n]) => ({ reason, count: n })) : [],
    };
  }, [data, side, count]);
  return (
    <LabSection
      title="ボールの軌道"
      note="打点から最初のバウンドまでの点列（約15 Hz）を曲線でつなぎます。色は打った側から見たポイントの勝敗です。着地の印は、塗りが位置の由来（観測・推定）、形と色がイン・アウトの判定です。欠測をはさむ区間は結ばず、欠測の間に1点だけ残った区間（例: 打点の直後が欠測）は線にせず数えます。"
      controls={
        <>
          <Segmented
            label="打った側"
            value={side}
            options={[
              { id: "A", label: sideLabels.A },
              { id: "B", label: sideLabels.B },
              { id: "both", label: "すべての打球" },
            ]}
            onChange={setSide}
          />
          <Segmented label="本数" value={count} options={COUNTS} onChange={setCount} />
        </>
      }
    >
      <TrajectoryView
        key={`${side}-${count}`}
        title="ボールの軌道（合成データ）"
        items={items}
        categories={OUTCOME_CATEGORIES}
        missing={missing}
        onOpenPoint={openPoint}
        initialView={side === "B" ? "behind_b" : "behind_a"}
        showPerf
      />
      {count !== "all" && (
        <p className="text-xs text-muted-foreground">本数を絞ったときは、描けない打球の内訳を「すべて」のときだけ示します（絞り込みの前の件数のため）。</p>
      )}
    </LabSection>
  );
}
