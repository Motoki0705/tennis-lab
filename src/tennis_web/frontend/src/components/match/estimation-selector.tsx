"use client";

import { Info } from "lucide-react";
import { usePathname, useRouter, useSearchParams } from "next/navigation";
import { useTransition } from "react";

import { Segmented } from "@/components/controls/segmented";
import type { EstimationMode } from "@/lib/contract/types";

export function EstimationSelector({ mode, available }: { mode: EstimationMode; available: boolean }) {
  const router = useRouter();
  const pathname = usePathname();
  const params = useSearchParams();
  const [pending, startTransition] = useTransition();

  if (!available) {
    return (
      <p role="status" className="flex items-start gap-2 border-t bg-muted/30 px-5 py-3 text-sm">
        <Info className="mt-0.5 size-4 shrink-0" aria-hidden />
        <span>この試合には最善推定の集計がないため、<strong>strict</strong> の統計を表示しています。</span>
      </p>
    );
  }

  function select(next: EstimationMode) {
    if (next === mode || pending) return;
    const query = new URLSearchParams(params);
    if (next === "strict") query.set("estimationMode", next);
    else query.delete("estimationMode");
    const href = query.size ? `${pathname}?${query}` : pathname;
    startTransition(() => router.push(href, { scroll: false }));
  }

  return (
    <div className="flex flex-wrap items-center gap-x-4 gap-y-2 border-t px-5 py-2.5" aria-busy={pending}>
      <div className="flex items-center gap-3">
        <span className="text-sm font-medium">統計</span>
        <Segmented compact label="統計の集計方法" value={mode} options={[["best_estimate", "最善推定"], ["strict", "strict"]]} onChange={select} />
      </div>
      <p role="status" className="text-xs leading-relaxed text-muted-foreground">
        {pending ? "統計を読み込み中…" : mode === "best_estimate"
          ? "「推定」は不足した入力を推定で補った項目です。"
          : "strict の集計を表示しています。最善推定で補った入力は使いません。"}
      </p>
    </div>
  );
}
