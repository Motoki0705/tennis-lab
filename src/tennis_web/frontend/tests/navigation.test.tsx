import assert from "node:assert/strict";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import { renderToStaticMarkup } from "react-dom/server";

import { FeatureNav, MatchNav } from "../src/components/app/sidebar-nav";
import { AnalysisTabsNav } from "../src/components/match/match-tabs";
import { activeAnalysisTab, ANALYSIS_TABS, defineAnalysisTabs, matchPath } from "../src/lib/navigation/analysis-tabs";
import { groupMatchesByMonth, sidebarMatchGroups } from "../src/lib/navigation/match-groups";
import { defineSidebarFeatures, SIDEBAR_FEATURES, type SidebarFeature } from "../src/lib/navigation/sidebar-features";
import { appPageRoutes, assertFeaturePages } from "./support/app-routes";

const root = path.dirname(path.dirname(fileURLToPath(import.meta.url)));
const routes = appPageRoutes(path.join(root, "src", "app"));

function links(html: string) {
  return [...html.matchAll(/<a [^>]*href="([^"]+)"[^>]*>/g)].map(([tag, href]) => ({
    href,
    current: /aria-current="([^"]+)"/.exec(tag)?.[1] ?? null,
  }));
}

test("every analysis tab has a page and every match page is a tab", () => {
  const tabRoutes = ANALYSIS_TABS.map((t) => `/matches/[matchId]${t.segment ? `/${t.segment}` : ""}`);
  const matchPages = [...routes].filter((route) => /^\/matches\/\[matchId\](?:\/[^/]+)?$/.test(route));
  assert.deepEqual(tabRoutes.sort(), matchPages.sort());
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

test("the analysis screens have short labels and precede the point list", () => {
  assert.deepEqual(
    ANALYSIS_TABS.map((t) => [t.segment, t.label]),
    [
      ["", "まとめ"],
      ["court", "コート分析"],
      ["strokes", "ショット別"],
      ["zones", "エリア別"],
      ["serve", "サーブ分析"],
      ["positions", "ポジショニング"],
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

test("every registered feature has a page, and one without a page fails", () => {
  assert.ok(routes.has("/matches") && routes.has("/access"), "the page scan must see pages inside route groups");
  assertFeaturePages(SIDEBAR_FEATURES, routes);
  assertFeaturePages(defineSidebarFeatures([{ ...practice, href: "/access" }]), routes);
  assert.throws(() => assertFeaturePages(defineSidebarFeatures([practice]), routes), /practice \(\/practice\)/);
});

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
  const at = "2026-12-01T00:00:00Z";
  const groups = groupMatchesByMonth([
    { id: "oct", playedOn: "2026-10-30", importedAt: at },
    { id: "undated", playedOn: null, importedAt: at },
    { id: "nov-1", playedOn: "2026-11-01", importedAt: at },
    { id: "nov-28-early", playedOn: "2026-11-28", importedAt: "2026-11-29T00:00:00Z" },
    { id: "nov-28-late", playedOn: "2026-11-28", importedAt: "2026-11-30T00:00:00Z" },
  ]);
  assert.deepEqual(
    groups.map((g) => [g.label, g.matches.map((m) => m.id)]),
    [
      ["2026年11月", ["nov-28-late", "nov-28-early", "nov-1"]],
      ["2026年10月", ["oct"]],
      ["日付不明", ["undated"]],
    ],
  );
  assert.throws(() => groupMatchesByMonth([{ id: "bad", playedOn: "2026/11/28", importedAt: at }]), /not YYYY-MM-DD/);
  assert.throws(() => groupMatchesByMonth([{ id: "bad", playedOn: null, importedAt: "2026-12-01" }]), /not an ISO date-time/);
});

test("API matches without a date stack up newest import first, then by id", () => {
  // The V6 API returns matches by ascending id with playedOn null.
  const api = [
    { id: "m-1", title: "v6 / video_000", playedOn: null, importedAt: "2026-12-05T08:04:56.168332Z" },
    { id: "m-2", title: "v6 / video_001", playedOn: null, importedAt: "2026-12-05T17:30:00.000001+09:00" },
    { id: "m-9", title: "v6 / video_002", playedOn: null, importedAt: "2026-12-06T09:00:00Z" },
    { id: "m-10", title: "v6 / video_003", playedOn: null, importedAt: "2026-12-06T09:00:00Z" },
  ];
  const [group, ...rest] = sidebarMatchGroups(api);
  assert.deepEqual(rest, []);
  assert.equal(group.label, "日付不明");
  assert.deepEqual(
    group.matches.map((m) => [m.href, m.dateLabel]),
    [
      ["/matches/m-10", "2026年12月6日に追加"],
      ["/matches/m-9", "2026年12月6日に追加"],
      ["/matches/m-2", "2026年12月5日に追加"],
      ["/matches/m-1", "2026年12月5日に追加"],
    ],
  );
  const html = renderToStaticMarkup(<MatchNav groups={[group]} pathname="/matches/m-2/court" />);
  assert.deepEqual(links(html).map((l) => [l.href, l.current]), [
    ["/matches/m-10", null],
    ["/matches/m-9", null],
    ["/matches/m-2", "true"],
    ["/matches/m-2/serve", null],
    ["/matches/m-2/positions", null],
    ["/matches/m-1", null],
  ]);
});

test("the match list shows both analysis shortcuts under the current match", () => {
  const groups = [{
    key: "2026-11",
    label: "2026年11月",
    matches: [
      { id: "a", title: "試合A", href: "/matches/a", dateLabel: "11月28日(土)" },
      { id: "ab", title: "試合AB", href: "/matches/ab", dateLabel: "11月27日(金)" },
    ],
  }];
  const nav = (pathname: string) => links(renderToStaticMarkup(<MatchNav groups={groups} pathname={pathname} />));
  assert.deepEqual(nav("/matches/a").map((l) => l.current), ["page", null, null, null]);
  assert.deepEqual(nav("/matches/a/court").map((l) => l.current), ["true", null, null, null]);
  assert.deepEqual(nav("/matches/ab/points").map((l) => l.current), [null, "true", null, null]);
  assert.deepEqual(nav("/matches").map((l) => l.current), [null, null]);
  assert.deepEqual(nav("/matches/ab/serve"), [
    { href: "/matches/a", current: null },
    { href: "/matches/ab", current: "true" },
    { href: "/matches/ab/serve", current: "page" },
    { href: "/matches/ab/positions", current: null },
  ]);
  assert.deepEqual(nav("/matches/a/positions"), [
    { href: "/matches/a", current: "true" },
    { href: "/matches/a/serve", current: null },
    { href: "/matches/a/positions", current: "page" },
    { href: "/matches/ab", current: null },
  ]);
});
