/**
 * Analysis tabs of a match. An entry here is the single registration of a
 * tab: its page lives at `src/app/matches/[matchId]/<segment>/page.tsx`, and
 * `tests/navigation.test.tsx` checks that the registry and the pages agree.
 */
export type AnalysisTab = {
  /** Path segment under `/matches/[matchId]`. The summary at the match root uses `""`. */
  segment: string;
  label: string;
  /** Also show a shortcut under the selected match in the sidebar. */
  showInSidebar?: boolean;
};

const SEGMENT = /^(?:[a-z][a-z0-9-]*)?$/;

/** Validates the registry so a broken entry fails loudly instead of hiding a tab. */
export function defineAnalysisTabs(tabs: readonly AnalysisTab[]): readonly AnalysisTab[] {
  if (tabs[0]?.segment !== "") throw new Error("The first analysis tab must be the summary at the match root.");
  const seen = new Set<string>();
  for (const tab of tabs) {
    if (!SEGMENT.test(tab.segment)) throw new Error(`Analysis tab segment ${JSON.stringify(tab.segment)} must be lowercase letters, digits and hyphens.`);
    if (seen.has(tab.segment)) throw new Error(`Analysis tab segment ${JSON.stringify(tab.segment)} is registered twice.`);
    if (!tab.label.trim()) throw new Error(`Analysis tab ${JSON.stringify(tab.segment)} needs a label.`);
    seen.add(tab.segment);
  }
  return tabs;
}

export const ANALYSIS_TABS = defineAnalysisTabs([
  { segment: "", label: "まとめ" },
  { segment: "court", label: "コート分析" },
  { segment: "strokes", label: "ショット別" },
  { segment: "zones", label: "エリア別" },
  { segment: "serve", label: "サーブ分析", showInSidebar: true },
  { segment: "positions", label: "ポジショニング", showInSidebar: true },
  { segment: "points", label: "ポイントと映像" },
]);

export function matchPath(matchId: string, segment = ""): string {
  const base = `/matches/${encodeURIComponent(matchId)}`;
  return segment ? `${base}/${segment}` : base;
}

/** The tab that `pathname` shows, or null when it is not a tab of this match. */
export function activeAnalysisTab(tabs: readonly AnalysisTab[], matchId: string, pathname: string): AnalysisTab | null {
  const base = matchPath(matchId);
  if (pathname === base) return tabs.find((t) => t.segment === "") ?? null;
  if (!pathname.startsWith(`${base}/`)) return null;
  const segment = pathname.slice(base.length + 1).split("/")[0];
  return tabs.find((t) => t.segment === segment) ?? null;
}
