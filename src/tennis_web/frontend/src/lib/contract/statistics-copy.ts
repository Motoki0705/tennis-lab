import copy from "./statistics-ja.json";
import type { Point } from "./types";

type MetricPresentation = { label: string; description: string };

const metrics = new Map<string, MetricPresentation>(Object.entries(copy.metrics));
const demoMetrics = new Map<string, MetricPresentation>(Object.entries(copy.demoMetrics));
const demoAliases = new Map<string, string>(Object.entries(copy.demoAliases));
const reasons = new Map(Object.entries(copy.reasons));
const rules = new Map(Object.entries(copy.estimateRules));
const tables = new Map(Object.entries(copy.estimateTables));

const UNKNOWN_METRIC: MetricPresentation = {
  label: "未登録の指標",
  description: "この指標の説明は準備中です。",
};
const UNKNOWN_REASON = "理由の詳細を表示できません。";

/** The match-scope variant of an API metric uses the same explanation as the side variant. */
export function metricPresentation(id: string): MetricPresentation {
  const baseId = id.replace(/:match$/, "");
  return metrics.get(demoAliases.get(baseId) ?? baseId) ?? demoMetrics.get(baseId) ?? UNKNOWN_METRIC;
}

export function reasonLabel(code: string): string {
  return reasons.get(code) ?? UNKNOWN_REASON;
}

export function estimateRuleLabel(rule: string): string {
  return rules.get(rule) ?? "未登録の推定規則";
}

export function estimateTableLabel(table: string): string {
  return tables.get(table) ?? "未登録の出所";
}

/** Match analytics reason tokens, independently of the Japanese wording. */
export function isConflictReason(code: string): boolean {
  return /(^|_)(conflict|conflicts|conflicting|mismatch|disagree)(_|$)/.test(code);
}

export function holdLabel(code: string): string {
  return isConflictReason(code) ? `矛盾　${reasonLabel(code)}` : reasonLabel(code);
}

/** Each overview point contributes once, even when both its winner and ending conflict. */
export function lossConflicts(points: readonly Pick<Point, "winnerHoldReason" | "terminalCauseHoldReason">[]) {
  const byReason = new Map<string, number>();
  let total = 0;
  for (const { winnerHoldReason, terminalCauseHoldReason } of points) {
    const labels = new Set<string>();
    for (const code of [winnerHoldReason, terminalCauseHoldReason]) {
      if (code && isConflictReason(code)) labels.add(reasonLabel(code));
    }
    if (!labels.size) continue;
    const reason = [...labels].join("・");
    byReason.set(reason, (byReason.get(reason) ?? 0) + 1);
    total++;
  }
  return { total, byReason: [...byReason] };
}

/** The API can concatenate several holds and exclusions in UnavailableValue.reason. */
export function reasonLabels(codes: string): string[] {
  const labels = new Set(codes.split(",").map((code) => code.trim()).filter(Boolean).map(reasonLabel));
  return labels.size > 0 ? [...labels] : [UNKNOWN_REASON];
}
