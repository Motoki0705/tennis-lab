"use client";

import { useState } from "react";

import type { PoseSequence } from "@/lib/viz3d/skeleton";
import type { SwingSet } from "@/lib/viz3d/synthetic/lab";

import { Segmented } from "../controls";
import { PoseView } from "../pose-view";
import { LabSection } from "./lab-section";

const NOTE: Record<SwingSet, string> = {
  same_spot:
    "同じ場所のフォアハンド2本（入った・ネットした）を、打点を0秒にそろえて比べます。ネットした方は振り遅れと膝の曲げが小さい合成データで、途中の数フレームは左腕の関節とボールが取れていません（骨は描かず、ボールの軌跡はそこで切れます）。",
  across_ends:
    "上の2本に、反対のエンドで打った1本（SMPLの関節）を加えます。並べると各枠のカメラがその選手の位置と向きに合わせて動き、重ねると腰の位置と向きを1本目にそろえます。",
};

export function PoseLab({ swings }: { swings: Record<SwingSet, PoseSequence[]> }) {
  const [set, setSet] = useState<SwingSet>("same_spot");
  return (
    <LabSection
      title="体の姿勢（関節の骨格）"
      note={NOTE[set]}
      controls={
        <Segmented
          label="比べる例"
          value={set}
          options={[
            { id: "same_spot", label: "同じ場所の2本" },
            { id: "across_ends", label: "エンドの違う3本" },
          ]}
          onChange={setSet}
        />
      }
    >
      <PoseView key={set} title="フォアハンドの骨格（合成データ）" sequences={swings[set]} showPerf />
    </LabSection>
  );
}
