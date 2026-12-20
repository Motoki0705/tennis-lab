import { estimateRuleLabel, holdLabel, isConflictReason } from "@/lib/contract/statistics-copy";
import { PRACTICAL_SOURCE_LABEL } from "@/components/metrics/metric-value";
import { outcomeSourceLabel, practicalOutcomeGroup, SHOT_RESULT_LABEL } from "@/lib/contract/shot-analysis";
import type { ShotAnalysisRow } from "@/lib/contract/types";
import { cn } from "@/lib/utils";

export function OutcomeResult({ shot }: { shot: Pick<ShotAnalysisRow, "outcome" | "practicalOutcome"> }) {
  const { outcome, practicalOutcome } = shot;
  const group = practicalOutcomeGroup(practicalOutcome);
  const reviewedOut = outcome.source === "prefer_reviewed_out_subtype" ? estimateRuleLabel(outcome.source) : null;
  const basis = reviewedOut ?? (practicalOutcome?.sources.length
    ? practicalOutcome.sources.map((source) => PRACTICAL_SOURCE_LABEL[source]).join("、")
    : outcome.source !== null
      ? outcomeSourceLabel(outcome.source)
      : holdLabel(outcome.holdReason ?? "immediate_result_unknown"));
  return (
    <span
      title={basis}
      aria-description={basis}
      className={cn(
        "text-xs whitespace-nowrap",
        group === "miss" ? "font-medium text-status-critical" : group === "legal" ? "text-foreground" : "text-muted-foreground",
      )}
    >
      {practicalOutcome === null ? (outcome.holdReason && isConflictReason(outcome.holdReason) ? "矛盾" : "結果不明")
        : SHOT_RESULT_LABEL[practicalOutcome.result]}
      {reviewedOut && <span className="ml-1 font-semibold text-status-critical">矛盾</span>}
    </span>
  );
}
