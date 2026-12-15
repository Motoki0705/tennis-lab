/**
 * Display names for reading-library relation kinds and experiment-node
 * relations. The stored `kind` is free
 * snake_case text and stays the source of truth: unlisted kinds are shown
 * verbatim, and every label keeps the raw kind reachable as a tooltip.
 * A Map, so a kind such as `constructor` never resolves to an inherited value.
 */
const RELATION_KIND_LABELS: ReadonlyMap<string, string> = new Map([
  ["extends", "拡張"],
  ["challenges", "反論・疑問"],
  ["qualifies", "条件付け"],
  ["applicable_to", "適用先"],
  ["addresses_same_question", "同じ問い"],
  ["comparison", "比較"],
  ["related", "関連"],
  ["supports", "支持"],
  ["contradicts", "矛盾"],
  ["uses", "利用"],
  ["builds_on", "土台"],
  ["inspired_by", "着想元"],
  // Experiment-node relations (`relations[].rel` in node frontmatter).
  ["compares", "比較"],
  ["evaluates", "評価"],
  ["supersedes", "置き換え"],
  ["retries", "再試行"],
  ["replicates", "再現"],
  ["confirms", "確認"],
]);

export function relationKindLabel(kind: string): string {
  return RELATION_KIND_LABELS.get(kind) ?? kind;
}
