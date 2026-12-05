"use client";

import type { PoseSequence } from "@/lib/viz3d/skeleton";

import { PoseView } from "../pose-view";
import { LabSection } from "./lab-section";

export function PoseLab({ sequences }: { sequences: PoseSequence[] }) {
  return (
    <LabSection
      title="体の姿勢（関節の骨格）"
      note="同じ場所のフォアハンド2本（入った・ネットした）を、打点を0秒にそろえて比べます。ネットした方は振り遅れと膝の曲げが小さい合成データで、途中の数フレームは左腕の関節が取れていません。"
    >
      <PoseView title="フォアハンドの骨格（合成データ）" sequences={sequences} showPerf />
    </LabSection>
  );
}
