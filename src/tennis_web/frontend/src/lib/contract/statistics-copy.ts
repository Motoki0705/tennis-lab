import copy from "./statistics-ja.json";

type MetricPresentation = { label: string; description: string };

const metrics = new Map<string, MetricPresentation>(Object.entries(copy.metrics));
const demoMetrics = new Map<string, MetricPresentation>(Object.entries(copy.demoMetrics));
const demoAliases = new Map<string, string>(Object.entries(copy.demoAliases));

const UNKNOWN_METRIC: MetricPresentation = {
  label: "未登録の指標",
  description: "この指標の説明は準備中です。",
};

/** The API metric a demo metric stands for (`demoAliases`), or the ID itself. */
export function apiMetricId(id: string): string {
  return demoAliases.get(id) ?? id;
}

/** The match-scope variant of an API metric uses the same explanation as the side variant. */
export function metricPresentation(id: string): MetricPresentation {
  const baseId = id.replace(/:match$/, "");
  return metrics.get(apiMetricId(baseId)) ?? demoMetrics.get(baseId) ?? UNKNOWN_METRIC;
}
