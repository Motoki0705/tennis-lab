/**
 * The sections of the match page, top to bottom, below the header. An entry is
 * the single registration of a section: it gets a jump chip here and a
 * component in `components/analysis/match-analysis.tsx`.
 */
export interface AnalysisSection {
  id: string;
  label: string;
  chip: string;
}

const ID = /^[a-z][a-z-]*$/;

/** Validates the registry so a broken entry fails loudly instead of hiding a section. */
export function defineSections<const T extends readonly AnalysisSection[]>(sections: T): T {
  const seen = new Set<string>();
  for (const { id, label, chip } of sections) {
    if (!ID.test(id)) throw new Error(`Section id ${JSON.stringify(id)} must be lowercase letters and hyphens.`);
    if (seen.has(id)) throw new Error(`Section ${id} is registered twice.`);
    if (!label.trim()) throw new Error(`Section ${id} needs a label.`);
    if (!chip.trim()) throw new Error(`Section ${id} needs a chip label.`);
    seen.add(id);
  }
  return sections;
}

export const ANALYSIS_SECTIONS = defineSections([
  { id: "flow", label: "試合の流れ", chip: "流れ" },
  { id: "key-numbers", label: "キー数値", chip: "数値" },
  { id: "losses", label: "どう失点したか", chip: "失点" },
  { id: "shots", label: "ショットと打った場所", chip: "ショット" },
  { id: "form", label: "フォームの比較", chip: "フォーム" },
  { id: "formation", label: "配置と打球", chip: "配置" },
  { id: "pressure", label: "重要ポイント・ラリーの長さ", chip: "重要" },
  { id: "serve", label: "サーブ", chip: "サーブ" },
  { id: "placement", label: "配球", chip: "配球" },
  { id: "points", label: "ポイントと映像", chip: "映像" },
] as const);

export type SectionId = (typeof ANALYSIS_SECTIONS)[number]["id"];

/** The DOM id of a section, used by the jump chips. */
export function sectionAnchor(id: SectionId): string {
  return `section-${id}`;
}
