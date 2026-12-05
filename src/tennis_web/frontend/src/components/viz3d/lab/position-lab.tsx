"use client";

import { useMemo, useState } from "react";

import type { SideId } from "@/lib/contract/types";
import type { SyntheticPositions } from "@/lib/viz3d/synthetic/positions";
import { POSITION_PHASES, type PositionPhase } from "@/lib/viz3d/synthetic/positions";

import { Segmented } from "../controls";
import { PositionView } from "../position-view";
import { LabSection } from "./lab-section";
import { useOpenPoint } from "./open-point";

const GROUPS = [
  { id: "won", label: "得点したポイント" },
  { id: "lost", label: "失点したポイント" },
];

export function PositionLab({ data, sideLabels }: { data: SyntheticPositions; sideLabels: Record<SideId, string> }) {
  const openPoint = useOpenPoint();
  const [phase, setPhase] = useState<PositionPhase>("serve_contact");
  const samples = useMemo(() => data.samples.filter((s) => s.phase === phase), [data, phase]);
  return (
    <LabSection
      title="選手の位置の分布"
      note="局面ごとの4人の位置を、各選手のペアが得点したポイントと失点したポイントに分けて並べます。点は1回の位置（塗り=観測・輪=推定）、面は集まり具合です。"
      controls={
        <Segmented label="局面" value={phase} options={POSITION_PHASES.map((p) => ({ id: p.id, label: p.label }))} onChange={setPhase} />
      }
    >
      <PositionView
        title="選手の位置（合成データ）"
        samples={samples}
        groups={GROUPS}
        missing={data.missing}
        sideLabels={sideLabels}
        onOpenPoint={openPoint}
        showPerf
      />
    </LabSection>
  );
}
