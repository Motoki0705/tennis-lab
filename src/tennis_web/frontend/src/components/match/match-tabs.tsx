"use client";

import { MatchLink } from "@/components/match/match-link";
import { usePathname } from "next/navigation";
import { motion } from "motion/react";
import { useEffect, useRef } from "react";

import { activeAnalysisTab, ANALYSIS_TABS, matchPath, type AnalysisTab } from "@/lib/navigation/analysis-tabs";
import { cn } from "@/lib/utils";

/** Registered analysis tabs of a match, with the one `pathname` shows selected. */
export function AnalysisTabsNav({ tabs, matchId, pathname }: { tabs: readonly AnalysisTab[]; matchId: string; pathname: string }) {
  const active = activeAnalysisTab(tabs, matchId, pathname);
  const navRef = useRef<HTMLElement>(null);
  useEffect(() => {
    // A sidebar or direct link may open a tab beyond the narrow viewport.
    const nav = navRef.current;
    const link = nav?.querySelector('a[aria-current="page"]');
    if (!nav || !link) return;
    const row = nav.getBoundingClientRect();
    const tab = link.getBoundingClientRect();
    if (tab.right > row.right) nav.scrollLeft += tab.right - row.right;
    else if (tab.left < row.left) nav.scrollLeft += tab.left - row.left;
  }, [active]);
  return (
    <nav ref={navRef} aria-label="試合の表示切り替え" className="sm:overflow-x-auto">
      <ul className="flex flex-wrap gap-1 rounded-xl bg-muted p-1 sm:w-fit sm:flex-nowrap">
        {tabs.map((tab) => {
          const href = matchPath(matchId, tab.segment);
          const selected = tab === active;
          return (
            <li key={tab.segment} className="relative flex-auto sm:flex-none">
              {selected && (
                <motion.span
                  layoutId="match-tab"
                  className="absolute inset-0 rounded-lg bg-card shadow-sm"
                  transition={{ type: "spring", bounce: 0.15, duration: 0.4 }}
                />
              )}
              <MatchLink
                href={href}
                prefetch="shell"
                aria-current={selected ? "page" : undefined}
                className={cn(
                  "relative flex min-h-11 items-center justify-center rounded-lg px-2 text-center text-xs whitespace-nowrap transition-colors motion-reduce:transition-none sm:px-4 sm:text-sm",
                  selected ? "font-medium text-foreground" : "text-muted-foreground hover:text-foreground",
                )}
              >
                {tab.label}
              </MatchLink>
            </li>
          );
        })}
      </ul>
    </nav>
  );
}

export function MatchTabs({ matchId }: { matchId: string }) {
  return <AnalysisTabsNav tabs={ANALYSIS_TABS} matchId={matchId} pathname={usePathname()} />;
}
