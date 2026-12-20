/**
 * The sections of the match page, top to bottom, below the header. An entry
 * is the single registration of a section: implemented sections get a jump
 * chip and a component in `components/analysis/match-analysis.tsx` (a test
 * checks the two agree). An `upcoming` entry reserves the place of a section
 * another task builds; it renders nothing and has no chip until it gets a
 * component and loses the flag.
 */
export type AnalysisSection =
  | { id: string; label: string; chip: string; upcoming?: false }
  | { id: string; label: string; upcoming: true };

const ID = /^[a-z][a-z-]*$/;

/** Validates the registry so a broken entry fails loudly instead of hiding a section. */
export function defineSections<const T extends readonly AnalysisSection[]>(sections: T): T {
  const seen = new Set<string>();
  for (const section of sections) {
    if (!ID.test(section.id)) throw new Error(`Section id ${JSON.stringify(section.id)} must be lowercase letters and hyphens.`);
    if (seen.has(section.id)) throw new Error(`Section ${section.id} is registered twice.`);
    if (!section.label.trim()) throw new Error(`Section ${section.id} needs a label.`);
    if (!section.upcoming && !section.chip.trim()) throw new Error(`Section ${section.id} needs a chip label.`);
    seen.add(section.id);
  }
  return sections;
}

export const ANALYSIS_SECTIONS = defineSections([
  { id: "flow", label: "試合の流れ", chip: "流れ" },
  { id: "key-numbers", label: "キー数値", chip: "数値" },
  { id: "losses", label: "どう失点したか", chip: "失点" },
  { id: "shots", label: "ショットと打った場所", chip: "ショット" },
  { id: "form", label: "フォームの違い", chip: "フォーム" },
  { id: "formation", label: "配置と打球", chip: "配置" },
  { id: "pressure", label: "重要ポイント・ラリーの長さ", chip: "重要" },
  { id: "serve", label: "サーブ", chip: "サーブ" },
  { id: "placement", label: "配球", chip: "配球" },
  { id: "points", label: "ポイントと映像", chip: "映像" },
] as const);

type Registered = (typeof ANALYSIS_SECTIONS)[number];
type Implemented = Extract<Registered, { chip: string }>;
export type SectionId = Registered["id"];
export type ImplementedSectionId = Implemented["id"];
export type UpcomingSectionId = Extract<Registered, { upcoming: true }>["id"];

/** Also typed for a registry without upcoming sections, where the narrowed type is empty. */
export function isUpcoming(section: AnalysisSection): section is Extract<AnalysisSection, { upcoming: true }> {
  return section.upcoming === true;
}

/** Sections with a component, in page order. */
export const IMPLEMENTED_SECTIONS: readonly Implemented[] = ANALYSIS_SECTIONS.filter((section): section is Implemented => !isUpcoming(section as AnalysisSection));

/** The DOM id of a section, used by the jump chips. */
export function sectionAnchor(id: SectionId): string {
  return `section-${id}`;
}
