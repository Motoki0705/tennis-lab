"use client";

import { useState } from "react";

import type { SideId } from "@/lib/contract/types";
import type { ServeItem } from "@/lib/viz3d/serves";

import { Segmented } from "../controls";
import { ServeView } from "../serve-view";
import { LabSection } from "./lab-section";
import { useOpenPoint } from "./open-point";

export function ServeLab({ serves, sideLabels }: { serves: Record<SideId, ServeItem[]>; sideLabels: Record<SideId, string> }) {
  const openPoint = useOpenPoint();
  const [server, setServer] = useState<SideId>("A");
  return (
    <LabSection
      title="サーブの比較"
      note="デュース／アド × 得点／失点の4つの枠に分け、同じカメラで一緒に回します。「重ねる」では1つのコートに重ね、サイドで絞れます。サイドと勝敗はデータ側の値をそのまま使います。"
      controls={
        <Segmented
          label="サーブした側"
          value={server}
          options={[
            { id: "A", label: sideLabels.A },
            { id: "B", label: sideLabels.B },
          ]}
          onChange={setServer}
        />
      }
    >
      <ServeView key={server} title="サーブの軌道（合成データ）" serves={serves[server]} serverSide={server} onOpenPoint={openPoint} showPerf />
    </LabSection>
  );
}
