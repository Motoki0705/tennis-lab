"use client";

import { Loader2 } from "lucide-react";

import { cn } from "@/lib/utils";

import { GLASS } from "./stage-parts";
import type { MotionProblem, MotionState } from "./use-motion";

const PROBLEM: Record<MotionProblem, { text: string; remedy: "again" | "reload" | null }> = {
  missing: { text: "3Dの動きがありません。", remedy: null },
  "signed-out": { text: "ログインの有効期限が切れました。ページを読み込み直してください。", remedy: "reload" },
  stale: { text: "集計が更新されました。ページを読み込み直してください。", remedy: "reload" },
  offline: { text: "つながりません。電波のよい場所で、もう一度お試しください。", remedy: "again" },
  failed: { text: "3Dの動きを読み込めませんでした。", remedy: "again" },
};

/** What the person should know about the 3D now: a part that could not be read and what they can do, that it is still being read, or a shot without motion. */
export function StageNotice({ motion, figures, loading, withoutMotion }: {
  motion: MotionState<unknown>;
  /** The figures' shape, which is read apart from the motions. */
  figures: { failed: boolean; retry: () => void };
  /** Some part of the 3D is still on its way. */
  loading: boolean;
  /** What to say of shots without a body motion, or null. */
  withoutMotion: string | null;
}) {
  const problem = motion.status === "problem" ? { ...PROBLEM[motion.problem], retry: motion.retry }
    : figures.failed ? { text: "選手の姿を読み込めませんでした。", remedy: "again" as const, retry: figures.retry } : null;
  if (problem === null && loading) {
    return (
      <p role="status" className={cn("flex items-center gap-2 rounded-full px-3 py-1.5 text-xs text-muted-foreground", GLASS)}>
        <Loader2 className="size-3.5 animate-spin motion-reduce:animate-none" aria-hidden />3Dの動きを読み込んでいます
      </p>
    );
  }
  const text = problem?.text ?? withoutMotion;
  if (text === null) return null;
  return (
    <p role="status" className={cn("pointer-events-auto flex items-center gap-2 rounded-full px-3 py-1.5 text-xs", GLASS)}>
      {text}
      {problem !== null && problem.remedy !== null && (
        <button type="button" onClick={problem.remedy === "again" ? problem.retry : () => window.location.reload()} className="min-h-8 rounded-full px-2 font-medium text-primary">
          {problem.remedy === "again" ? "もう一度" : "読み込み直す"}
        </button>
      )}
    </p>
  );
}
