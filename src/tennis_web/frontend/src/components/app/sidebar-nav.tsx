"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";

import { MatchLink } from "@/components/match/match-link";
import { ANALYSIS_TABS, matchPath } from "@/lib/navigation/analysis-tabs";
import type { SidebarMatchGroup } from "@/lib/navigation/match-groups";
import { isWithin } from "@/lib/navigation/paths";
import { SIDEBAR_FEATURES, type SidebarFeature } from "@/lib/navigation/sidebar-features";
import { cn } from "@/lib/utils";

const itemClass = (active: boolean) =>
  cn(
    "flex w-full min-w-0 rounded-lg px-2.5 py-2 text-sm transition-colors outline-none focus-visible:ring-3 focus-visible:ring-sidebar-ring/50",
    active
      ? "bg-sidebar-accent font-medium text-sidebar-accent-foreground"
      : "text-sidebar-foreground/85 hover:bg-sidebar-accent/60 hover:text-sidebar-foreground",
  );

function currentAttr(pathname: string, href: string): "page" | "true" | undefined {
  if (pathname === href) return "page";
  return isWithin(pathname, href) ? "true" : undefined;
}

/** Registered features; renders nothing while none is registered. */
export function FeatureNav({ features, pathname }: { features: readonly SidebarFeature[]; pathname: string }) {
  if (features.length === 0) return null;
  return (
    <section aria-label="機能">
      <ul className="flex flex-col gap-0.5">
        {features.map((feature) => {
          const Icon = feature.icon;
          const current = currentAttr(pathname, feature.href);
          return (
            <li key={feature.id}>
              <Link href={feature.href} aria-current={current} className={cn(itemClass(current !== undefined), "items-center gap-2")}>
                <Icon className="size-4 shrink-0" />
                <span className="truncate">{feature.label}</span>
              </Link>
            </li>
          );
        })}
      </ul>
    </section>
  );
}

export function SidebarFeatures() {
  return <FeatureNav features={SIDEBAR_FEATURES} pathname={usePathname()} />;
}

const SIDEBAR_TABS = ANALYSIS_TABS.filter((tab) => tab.showInSidebar);

/** Matches grouped by month, newest first, with the open match highlighted. */
export function MatchNav({ groups, pathname }: { groups: readonly SidebarMatchGroup[]; pathname: string }) {
  return (
    <div className="flex flex-col gap-4">
      {groups.map((group) => (
        <div key={group.key} className="flex flex-col gap-0.5">
          <h3 className="px-2.5 pb-1 text-[11px] text-muted-foreground">{group.label}</h3>
          <ul className="flex flex-col gap-0.5">
            {group.matches.map((match) => {
              const current = currentAttr(pathname, match.href);
              const MatchTitleLink = current ? MatchLink : Link;
              return (
                <li key={match.id}>
                  <MatchTitleLink href={match.href} aria-current={current} className={cn(itemClass(current !== undefined), "flex-col")}>
                    <span className="truncate">{match.title}</span>
                    {match.roster && <span className="truncate text-xs font-normal text-muted-foreground" title={match.roster}>{match.roster}</span>}
                    <span className="truncate text-xs font-normal text-muted-foreground">{match.dateLabel}</span>
                  </MatchTitleLink>
                  {current && SIDEBAR_TABS.length > 0 && (
                    <ul className="mt-1 ml-3 border-l border-sidebar-border pl-2">
                      {SIDEBAR_TABS.map((tab) => {
                        const href = matchPath(match.id, tab.segment);
                        const active = currentAttr(pathname, href);
                        return (
                          <li key={tab.segment}>
                            <MatchLink href={href} aria-current={active} className={itemClass(active !== undefined)}>
                              {tab.label}
                            </MatchLink>
                          </li>
                        );
                      })}
                    </ul>
                  )}
                </li>
              );
            })}
          </ul>
        </div>
      ))}
    </div>
  );
}

export function SidebarMatches({ groups }: { groups: readonly SidebarMatchGroup[] }) {
  return <MatchNav groups={groups} pathname={usePathname()} />;
}
