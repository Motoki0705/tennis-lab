import { CITATION_ROLES } from "@/lib/citation-types";
import type { CitationRole } from "@/lib/citation-types";

export const SHORT_ROLES: Record<CitationRole, string> = {
  foundation: "基盤",
  component: "個別技術",
  comparison: "比較対象",
  related: "関連研究",
  benchmark: "データセット",
};

/** One hue per role; edges, legend dots and role chips share it. */
export const ROLE_COLORS: Record<CitationRole, string> = {
  comparison: "#e2b45e",
  foundation: "#72b8ea",
  component: "#ad97ec",
  related: "#6fcaa6",
  benchmark: "#ec9480",
};
export const UNDECIDED_COLOR = "#8d9ca5";

/** Colour of a relation: the filtered role, else its first role in canonical order. */
export function relationColor(
  roles: readonly CitationRole[],
  filter: CitationRole | "",
): string {
  if (filter) return ROLE_COLORS[filter];
  const first = CITATION_ROLES.find((r) => roles.includes(r));
  return first ? ROLE_COLORS[first] : UNDECIDED_COLOR;
}
