import assert from "node:assert/strict";
import { existsSync, readdirSync } from "node:fs";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import { renderToStaticMarkup } from "react-dom/server";

import { FeatureNav, MatchNav } from "../src/components/app/sidebar-nav";
import { AnalysisTabsNav } from "../src/components/match/match-tabs";
import { activeAnalysisTab, ANALYSIS_TABS, defineAnalysisTabs, matchPath } from "../src/lib/navigation/analysis-tabs";
import { groupMatchesByMonth } from "../src/lib/navigation/match-groups";
import { defineSidebarFeatures, type SidebarFeature } from "../src/lib/navigation/sidebar-features";

const root = path.dirname(path.dirname(fileURLToPath(import.meta.url)));
const matchRoutes = path.join(root, "src", "app", "matches", "[matchId]");

function links(html: string) {
  return [...html.matchAll(/<a [^>]*href="([^"]+)"[^>]*>/g)].map(([tag, href]) => ({
    href,
    current: /aria-current="([^"]+)"/.exec(tag)?.[1] ?? null,
  }));
}

test("every analysis tab has a page and every match page is a tab", () => {
  const pages = readdirSync(matchRoutes, { withFileTypes: true })
    .filter((entry) => entry.isDirectory() && existsSync(path.join(matchRoutes, entry.name, "page.tsx")))
    .map((entry) => entry.name);
  assert.ok(existsSync(path.join(matchRoutes, "page.tsx")), "the summary tab needs its page");
  assert.deepEqual(ANALYSIS_TABS.map((t) => t.segment).filter(Boolean).sort(), pages.sort());
});

test("registering one more analysis tab adds it after the existing tabs", () => {
  const tabs = defineAnalysisTabs([...ANALYSIS_TABS, { segment: "shot-types", label: "ショット種類" }]);
  const html = renderToStaticMarkup(<AnalysisTabsNav tabs={tabs} matchId="m-1" pathname="/matches/m-1/shot-types" />);
  assert.deepEqual(links(html), [
    ...ANALYSIS_TABS.map((t) => ({ href: matchPath("m-1", t.segment), current: null })),
    { href: "/matches/m-1/shot-types", current: "page" },
  ]);
  assert.match(html, /ショット種類/);

  const summary = renderToStaticMarkup(<AnalysisTabsNav tabs={ANALYSIS_TABS} matchId="m-1" pathname="/matches/m-1" />);
  assert.deepEqual(links(summary).map((l) => l.current), ["page", ...ANALYSIS_TABS.slice(1).map(() => null)]);
});

test("the shot analysis screens are registered after the court map, with short labels", () => {
  assert.deepEqual(
    ANALYSIS_TABS.map((t) => [t.segment, t.label]),
    [
      ["", "まとめ"],
      ["court", "コート分析"],
      ["strokes", "ショット別"],
      ["zones", "エリア別"],
      ["points", "ポイントと映像"],
    ],
  );
});

test("the open tab follows the path, including pages below a tab", () => {
  assert.equal(activeAnalysisTab(ANALYSIS_TABS, "m-1", "/matches/m-1")?.segment, "");
  assert.equal(activeAnalysisTab(ANALYSIS_TABS, "m-1", "/matches/m-1/court")?.segment, "court");
  assert.equal(activeAnalysisTab(ANALYSIS_TABS, "m-1", "/matches/m-1/court/detail")?.segment, "court");
  assert.equal(activeAnalysisTab(ANALYSIS_TABS, "m-1", "/matches/m-1/unknown"), null);
  assert.equal(activeAnalysisTab(ANALYSIS_TABS, "m-1", "/matches/m-10"), null);
  assert.equal(matchPath("a b", "court"), "/matches/a%20b/court");
});

test("a broken analysis tab registration fails loudly", () => {
  assert.throws(() => defineAnalysisTabs([{ segment: "court", label: "コート" }]), /first analysis tab/);
  assert.throws(() => defineAnalysisTabs([...ANALYSIS_TABS, { segment: "court", label: "重複" }]), /registered twice/);
  assert.throws(() => defineAnalysisTabs([...ANALYSIS_TABS, { segment: "Shot Types", label: "x" }]), /lowercase/);
  assert.throws(() => defineAnalysisTabs([...ANALYSIS_TABS, { segment: "x", label: " " }]), /needs a label/);
});

const Icon = ({ className }: { className?: string }) => <svg className={className} />;
const practice: SidebarFeature = { id: "practice", label: "練習メニュー", href: "/practice", icon: Icon };

test("the feature section shows only registered features", () => {
  assert.equal(renderToStaticMarkup(<FeatureNav features={defineSidebarFeatures([])} pathname="/matches" />), "");

  const features = defineSidebarFeatures([practice]);
  const html = renderToStaticMarkup(<FeatureNav features={features} pathname="/practice/week-1" />);
  assert.match(html, /aria-label="機能"/);
  assert.match(html, /練習メニュー/);
  assert.deepEqual(links(html), [{ href: "/practice", current: "true" }]);
  assert.deepEqual(links(renderToStaticMarkup(<FeatureNav features={features} pathname="/matches" />)), [{ href: "/practice", current: null }]);
});

test("a broken feature registration fails loudly", () => {
  assert.throws(() => defineSidebarFeatures([practice, { ...practice, href: "/other" }]), /must be unique/);
  assert.throws(() => defineSidebarFeatures([practice, { ...practice, id: "copy" }]), /registered twice/);
  for (const href of ["//evil.example", "/practice/", "/Practice"] as const) {
    assert.throws(() => defineSidebarFeatures([{ ...practice, href }]), /needs an app path/);
  }
});

test("matches are listed newest first in month groups, undated last", () => {
  const groups = groupMatchesByMonth([
    { id: "oct", playedOn: "2026-10-30" },
    { id: "undated", playedOn: null },
    { id: "nov-1", playedOn: "2026-11-01" },
    { id: "nov-28", playedOn: "2026-11-28" },
    { id: "nov-28-later", playedOn: "2026-11-28" },
  ]);
  assert.deepEqual(
    groups.map((g) => [g.label, g.matches.map((m) => m.id)]),
    [
      ["2026年11月", ["nov-28", "nov-28-later", "nov-1"]],
      ["2026年10月", ["oct"]],
      ["日付不明", ["undated"]],
    ],
  );
  assert.throws(() => groupMatchesByMonth([{ id: "bad", playedOn: "2026/11/28" }]), /not YYYY-MM-DD/);
});

test("the match list marks the open match on every tab", () => {
  const groups = [{
    key: "2026-11",
    label: "2026年11月",
    matches: [
      { id: "a", title: "試合A", href: "/matches/a", dateLabel: "11月28日(土)" },
      { id: "ab", title: "試合AB", href: "/matches/ab", dateLabel: "11月27日(金)" },
    ],
  }];
  const current = (pathname: string) => links(renderToStaticMarkup(<MatchNav groups={groups} pathname={pathname} />)).map((l) => l.current);
  assert.deepEqual(current("/matches/a"), ["page", null]);
  assert.deepEqual(current("/matches/a/court"), ["true", null]);
  assert.deepEqual(current("/matches/ab/points"), [null, "true"]);
  assert.deepEqual(current("/matches"), [null, null]);
});
