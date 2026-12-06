"use client";

import { useState } from "react";

import type { ServeItem } from "@/lib/viz3d/serves";
import type { CourtSide } from "@/lib/viz3d/side";

import { Segmented } from "@/components/controls/segmented";
import { ServeView } from "../serve-view";
import { LabSection } from "./lab-section";
import { useOpenPoint } from "./open-point";

export function ServeLab({ serves, sideLabels }: { serves: Record<CourtSide, ServeItem[]>; sideLabels: Record<CourtSide, string> }) {
  const openPoint = useOpenPoint();
  const [server, setServer] = useState<CourtSide>("A");
  return (
    <LabSection
      title="サーブの比較"
      note="デュース／アド × 得点／失点の4つの枠に分け、同じカメラで一緒に回します。「重ねる」では1つのコートに重ね、サイドで絞れます。サイドと勝敗はデータ側の値をそのまま使います。"
      controls={
        <Segmented
          compact
          label="サーブした側"
          value={server}
          options={[
            ["A", sideLabels.A],
            ["B", sideLabels.B],
          ]}
          onChange={setServer}
        />
      }
    >
      <ServeView
        key={server}
        title="サーブの軌道（合成データ）"
        serves={serves[server]}
        serverSide={server}
        onOpenPoint={openPoint}
        showPerf
      />
    </LabSection>
  );
}
