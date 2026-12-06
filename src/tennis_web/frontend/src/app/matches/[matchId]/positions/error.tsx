"use client";

import { Button } from "@/components/ui/button";

export default function PositionsError({ retry }: { retry: () => void }) {
  return (
    <section className="flex flex-col items-start gap-2 rounded-2xl border bg-card p-6" role="alert">
      <h2 className="font-semibold">ポジショニング分析を表示できませんでした</h2>
      <p className="text-sm text-muted-foreground">データを読み込めないか、試合と位置データの集計が一致していません。</p>
      <Button type="button" variant="outline" onClick={retry}>再読み込み</Button>
    </section>
  );
}
