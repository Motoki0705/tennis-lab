import { CircleCheck, CircleDashed, CircleSlash } from "lucide-react";

import { KIND_META } from "@/components/metrics/value-kind";
import {
  OUTCOME_DEPENDENT_CONFIRMATION,
  outcomeSourceLabel,
  reasonLabel,
  SHOT_RESULT_LABEL,
  shotOutcomeGroup,
} from "@/lib/contract/shot-analysis";
import type { ShotAnalysisOutcome } from "@/lib/contract/types";
import { cn } from "@/lib/utils";

/** How a shot's result was decided. Only `confirmed` is a person's judgement. */
const OUTCOME_KIND: Record<ShotAnalysisOutcome["kind"], { label: string; help: string; icon: typeof CircleCheck; className: string }> = {
  confirmed: { label: "人が確認", help: "人が確かめた結果", icon: CircleCheck, className: KIND_META.confirmed.className },
  reference: { label: "参考", help: "自動判定など、人が確かめていない結果", icon: CircleDashed, className: KIND_META.reference.className },
  unavailable: { label: "判定なし", help: "結果を決められない", icon: CircleSlash, className: KIND_META.unavailable.className },
};

/** A static pill for the kind of an outcome; it is not focusable, so it can sit inside a button. */
export function OutcomeKindPill({ kind, className }: { kind: ShotAnalysisOutcome["kind"]; className?: string }) {
  const meta = OUTCOME_KIND[kind];
  const Icon = meta.icon;
  return (
    <span
      className={cn(
        "inline-flex items-center gap-1 rounded-full border px-1.5 py-0.5 text-[10px] leading-none font-medium whitespace-nowrap",
        meta.className,
        className,
      )}
    >
      <Icon className="size-2.5" aria-hidden />
      {meta.label}
    </span>
  );
}

/** True when the result is known but the miss rates count it as unresolved. */
export function isHeldResult(outcome: ShotAnalysisOutcome): boolean {
  return outcome.result !== null && outcome.holdReason === OUTCOME_DEPENDENT_CONFIRMATION;
}

/** The result of a shot as the miss rate reads it, with its kind. */
export function OutcomeResult({ outcome, className }: { outcome: ShotAnalysisOutcome; className?: string }) {
  const group = shotOutcomeGroup(outcome);
  return (
    <span className={cn("flex flex-col items-end gap-1 text-right", className)}>
      <span
        className={cn(
          "text-xs whitespace-nowrap",
          group === "miss" ? "font-medium text-status-critical" : group === "legal" ? "text-foreground" : "text-muted-foreground",
        )}
      >
        {outcome.result === null ? "結果不明" : SHOT_RESULT_LABEL[outcome.result]}
      </span>
      <OutcomeKindPill kind={outcome.kind} />
    </span>
  );
}

/** Where the result comes from, or why there is none, in one line. */
export function outcomeBasis(outcome: ShotAnalysisOutcome): string {
  if (outcome.result === null) {
    if (outcome.holdReason === null) throw new Error("An outcome without a result needs a hold reason.");
    return `結果不明の理由: ${reasonLabel(outcome.holdReason)}`;
  }
  if (outcome.source === null) throw new Error("An outcome with a result needs its source.");
  const basis = `判定: ${outcomeSourceLabel(outcome.source)}`;
  return isHeldResult(outcome) ? `${basis}（ミス率では保留）` : basis;
}

/** Key to the outcome pills of a shot list. */
export function OutcomeLegend({ held }: { held: boolean }) {
  return (
    <div className="flex flex-col gap-1 text-[11px] leading-snug text-muted-foreground">
      <p className="flex flex-wrap items-center gap-x-3 gap-y-1">
        <span>判定の見方:</span>
        {(Object.keys(OUTCOME_KIND) as ShotAnalysisOutcome["kind"][]).map((kind) => (
          <span key={kind} className="flex items-center gap-1">
            <OutcomeKindPill kind={kind} />
            {OUTCOME_KIND[kind].help}
          </span>
        ))}
      </p>
      {held && (
        <p>
          「ミス率では保留」の打球は、片方の結果しか確かめられない根拠（次の打球が続いた、など）で決まっています。ミス率の母数には入れていません。
        </p>
      )}
    </div>
  );
}
