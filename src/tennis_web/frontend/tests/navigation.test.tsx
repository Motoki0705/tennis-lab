import assert from "node:assert/strict";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import { renderToStaticMarkup } from "react-dom/server";

import { FeatureNav, MatchNav } from "../src/components/app/sidebar-nav";
import { groupMatchesByMonth, matchPath, sidebarMatchGroups } from "../src/lib/navigation/match-groups";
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

test("a match has one analysis page and no pages below it", () => {
  const matchPages = [...routes].filter((route) => route.startsWith("/matches/[matchId]"));
  assert.deepEqual(matchPages, ["/matches/[matchId]"]);
  assert.equal(matchPath("a b"), "/matches/a%20b");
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
  // The API returns matches by ascending id with playedOn null.
  const api = [
    { id: "m-1", title: "match_001", playedOn: null, importedAt: "2026-12-05T08:04:56.168332Z" },
    { id: "m-2", title: "match_002", playedOn: null, importedAt: "2026-12-05T17:30:00.000001+09:00" },
    { id: "m-9", title: "match_003", playedOn: null, importedAt: "2026-12-06T09:00:00Z" },
    { id: "m-10", title: "match_004", playedOn: null, importedAt: "2026-12-06T09:00:00Z" },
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
  const html = renderToStaticMarkup(<MatchNav groups={[group]} pathname="/matches/m-2" />);
  assert.deepEqual(links(html).map((l) => [l.href, l.current]), [
    ["/matches/m-10", null],
    ["/matches/m-9", null],
    ["/matches/m-2", "page"],
    ["/matches/m-1", null],
  ]);
});

test("the match list names registered players and never shows a player ID", () => {
  const roster = (players: [string, boolean][]) => {
    const [group] = sidebarMatchGroups([{
      id: "m-1", title: "match_001", playedOn: null, importedAt: "2026-12-05T08:04:56Z",
      players: players.map(([displayName, nameIsPlaceholder]) => ({ id: displayName, displayName, nameIsPlaceholder, role: null })),
    }]);
    return group.matches[0].roster;
  };
  assert.equal(roster([["佐藤", false], ["田中", false], ["鈴木", false], ["高橋", false]]), "佐藤・田中・鈴木・高橋");
  assert.equal(roster([["佐藤", false], ["person_07", true], ["田中", false], ["person_11", true]]), "佐藤・田中・ほか2人");
  assert.equal(roster([["person_01", true], ["person_02", true]]), undefined);
});

test("the match list marks the open match and has no shortcuts below it", () => {
  const groups = [{
    key: "2026-11",
    label: "2026年11月",
    matches: [
      { id: "a", title: "試合A", href: "/matches/a", dateLabel: "11月28日(土)" },
      { id: "ab", title: "試合AB", href: "/matches/ab", dateLabel: "11月27日(金)" },
    ],
  }];
  const nav = (pathname: string) => links(renderToStaticMarkup(<MatchNav groups={groups} pathname={pathname} />));
  assert.deepEqual(nav("/matches/a"), [{ href: "/matches/a", current: "page" }, { href: "/matches/ab", current: null }]);
  assert.deepEqual(nav("/matches/ab"), [{ href: "/matches/a", current: null }, { href: "/matches/ab", current: "page" }]);
  assert.deepEqual(nav("/matches").map((l) => l.current), [null, null]);
});
