"use client";

import { Button } from "@/components/ui/button";
import type { BackendIssue } from "@/lib/data/backend";

const messages = {
  unavailable: ["試合データに接続できません", "配信元のPCまたはサーバーが停止している可能性があります。接続が戻ってから再試行してください。"],
  stale: ["試合の集計を更新する必要があります", "試合のデータが更新されました。集計が作り直されたら再試行してください。"],
  failed: ["試合データを取得できませんでした", "時間をおいて再試行してください。"],
} as const;

export function BackendFeedback({ issue, brief = false }: { issue: BackendIssue; brief?: boolean }) {
  const [title, description] = messages[issue];
  if (brief) return <p className="px-2.5 text-sm text-muted-foreground">{title}。</p>;
  return (
    <section role="alert" className="m-4 flex flex-col items-start gap-3 rounded-xl border bg-card p-4 sm:p-6">
      <h2 className="text-lg font-semibold">{title}</h2>
      <p className="text-sm text-muted-foreground">{description}</p>
      <Button variant="outline" onClick={() => window.location.reload()}>再試行</Button>
    </section>
  );
}
