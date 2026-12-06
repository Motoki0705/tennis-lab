"use client";

import { useMemo, useState } from "react";

import type { PositionPhase } from "@/lib/contract/types";
import type { CourtSide } from "@/lib/viz3d/side";
import type { SyntheticPositions } from "@/lib/viz3d/synthetic/positions";
import { POSITION_PHASES } from "@/lib/viz3d/synthetic/positions";

import { Segmented } from "@/components/controls/segmented";
import { PositionView } from "../position-view";
import { LabSection } from "./lab-section";
import { useOpenPoint } from "./open-point";

const GROUPS = [
  { id: "won", label: "得点したポイント" },
  { id: "lost", label: "失点したポイント" },
];

export function PositionLab({ data, sideLabels }: { data: SyntheticPositions; sideLabels: Record<CourtSide, string> }) {
  const openPoint = useOpenPoint();
  const [phase, setPhase] = useState<PositionPhase>("serve_contact");
  const samples = useMemo(() => data.samples.filter((s) => s.phase === phase), [data, phase]);
  return (
    <LabSection
      title="選手の位置の分布"
      note="局面ごとの4人の位置を、各選手のペアが得点したポイントと失点したポイントに分けて並べます。点は1回の位置（塗り=観測・輪=推定・灰色の中心=観測か推定か不明）、面は集まり具合です。欠測の件数は、選んだ局面の分です。"
      controls={
        <Segmented compact label="局面" value={phase} options={POSITION_PHASES.map((p) => [p.id, p.label] as const)} onChange={setPhase} />
      }
    >
      <PositionView
        title="選手の位置（合成データ）"
        samples={samples}
        groups={GROUPS}
        missing={data.missing[phase]}
        sideLabels={sideLabels}
        onOpenPoint={openPoint}
        showPerf
      />
    </LabSection>
  );
}
