"use client";

import { useState } from "react";

import type { ServeItem } from "@/lib/viz3d/serves";
import type { CourtSide } from "@/lib/viz3d/side";
import { DEFAULT_TRAJECTORY_LIMIT } from "@/lib/viz3d/trajectories";

import { Segmented } from "@/components/controls/segmented";
import { ServeView } from "../serve-view";
import { LabSection } from "./lab-section";
import { useOpenPoint } from "./open-point";

export function ServeLab({ serves, sideLabels }: { serves: Record<CourtSide, ServeItem[]>; sideLabels: Record<CourtSide, string> }) {
  const openPoint = useOpenPoint();
  const [server, setServer] = useState<CourtSide>("A");
  // A small limit shows how both displays count what they leave out.
  const [limit, setLimit] = useState<"10" | "default">("default");
  return (
    <LabSection
      title="サーブの比較"
      note="デュース／アド × 得点／失点の4つの枠に分け、同じカメラで一緒に回します。「重ねる」では1つのコートに重ね、サイドで絞れます。サイドと勝敗はデータ側の値をそのまま使います。"
      controls={
        <>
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
          <Segmented
            compact
            label="描く上限"
            value={limit}
            options={[
              ["10", "10本"],
              ["default", `${DEFAULT_TRAJECTORY_LIMIT}本（既定）`],
            ]}
            onChange={setLimit}
          />
        </>
      }
    >
      <ServeView
        key={server}
        title="サーブの軌道（合成データ）"
        serves={serves[server]}
        serverSide={server}
        limit={limit === "10" ? 10 : DEFAULT_TRAJECTORY_LIMIT}
        onOpenPoint={openPoint}
        showPerf
      />
    </LabSection>
  );
}
