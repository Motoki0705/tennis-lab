import copy from "./statistics-ja.json";

type MetricPresentation = { label: string; description: string };

const metrics = new Map<string, MetricPresentation>(Object.entries(copy.metrics));
const demoMetrics = new Map<string, MetricPresentation>(Object.entries(copy.demoMetrics));
const demoAliases = new Map<string, string>(Object.entries(copy.demoAliases));
const reasons = new Map(Object.entries(copy.reasons));
const rules = new Map(Object.entries(copy.estimateRules));

const UNKNOWN_METRIC: MetricPresentation = {
  label: "未登録の指標",
  description: "この指標の説明は準備中です。",
};
const UNKNOWN_REASON = "理由の詳細を表示できません。";

/** The API metric a demo metric stands for (`demoAliases`), or the ID itself. */
export function apiMetricId(id: string): string {
  return demoAliases.get(id) ?? id;
}

/** The match-scope variant of an API metric uses the same explanation as the side variant. */
export function metricPresentation(id: string): MetricPresentation {
  const baseId = id.replace(/:match$/, "");
  return metrics.get(apiMetricId(baseId)) ?? demoMetrics.get(baseId) ?? UNKNOWN_METRIC;
}

export function reasonLabel(code: string): string {
  return reasons.get(code) ?? UNKNOWN_REASON;
}

/** The Japanese wording of an estimate rule, such as a serve number's basis. */
export function estimateRuleLabel(rule: string): string {
  return rules.get(rule) ?? "未登録の推定規則";
}

/** Match analytics reason tokens, independently of the Japanese wording. */
export function isConflictReason(code: string): boolean {
  return /(^|_)(conflict|conflicts|conflicting|mismatch|disagree)(_|$)/.test(code);
}

export function holdLabel(code: string): string {
  return isConflictReason(code) ? `矛盾　${reasonLabel(code)}` : reasonLabel(code);
}
