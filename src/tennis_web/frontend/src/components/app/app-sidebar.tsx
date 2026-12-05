import { LogOut, Plus, UserRound } from "lucide-react";
import Link from "next/link";
import { Suspense } from "react";

import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Skeleton } from "@/components/ui/skeleton";
import { requireApprovedAccess } from "@/lib/auth/access";
import { logOut } from "@/lib/auth/actions";
import { listMatches } from "@/lib/data";
import { authRequired } from "@/lib/data/settings";
import { formatMonthDay } from "@/lib/format";
import { matchPath } from "@/lib/navigation/analysis-tabs";
import { groupMatchesByMonth } from "@/lib/navigation/match-groups";
import { BrandMark } from "./brand";
import { SidebarFeatures, SidebarMatches, type SidebarMatchGroup } from "./sidebar-nav";

/**
 * Sidebar content, from the top: new match, registered features, the match
 * list and the account. The shell shows it on the left or in the mobile sheet.
 */
export function AppSidebar() {
  return (
    <div className="flex h-full min-h-0 flex-col">
      <div className="flex h-14 shrink-0 items-center px-4">
        <Link href="/matches" className="flex items-center gap-2 rounded-md font-semibold tracking-tight">
          <BrandMark />
        </Link>
      </div>
      <div className="shrink-0 px-3 pb-3">
        <NewMatch />
      </div>
      <nav aria-label="サイドバー" className="flex min-h-0 flex-1 flex-col gap-5 overflow-y-auto px-3 pb-4">
        <SidebarFeatures />
        <section aria-label="試合" className="flex flex-col gap-2">
          <h2 className="px-2.5 text-sm font-semibold">試合</h2>
          <Suspense fallback={<MatchListSkeleton />}>
            <MatchList />
          </Suspense>
        </section>
      </nav>
      <div className="shrink-0 border-t border-sidebar-border p-3">
        <Suspense fallback={<Skeleton className="h-9 w-full" />}>
          <SidebarAccount />
        </Suspense>
      </div>
    </div>
  );
}

/** Starting a match from a video is a later stage, so this is shown as not yet available. */
function NewMatch() {
  return (
    <button
      type="button"
      disabled
      className="flex w-full items-center gap-2 rounded-lg px-2.5 py-2 text-left text-sm text-muted-foreground"
    >
      <Plus className="size-4 shrink-0" aria-hidden />
      <span className="flex-1">新しい試合</span>
      <Badge variant="outline" className="font-normal text-muted-foreground">
        準備中
      </Badge>
    </button>
  );
}

async function MatchList() {
  const matches = await listMatches();
  if (matches.length === 0) {
    return <p className="px-2.5 text-sm text-muted-foreground">閲覧できる試合はまだありません。</p>;
  }
  const groups: SidebarMatchGroup[] = groupMatchesByMonth(matches).map((group) => ({
    key: group.key,
    label: group.label,
    matches: group.matches.map((m) => ({ id: m.id, title: m.title, href: matchPath(m.id), dateLabel: formatMonthDay(m.playedOn) })),
  }));
  return <SidebarMatches groups={groups} />;
}

function MatchListSkeleton() {
  return (
    <div className="flex flex-col gap-2 px-2.5" aria-hidden>
      {[0, 1, 2].map((i) => (
        <Skeleton key={i} className="h-9 w-full" />
      ))}
    </div>
  );
}

async function SidebarAccount() {
  if (!authRequired()) {
    return (
      <p className="flex items-center gap-2 px-1 text-xs text-muted-foreground">
        <UserRound className="size-4 shrink-0" aria-hidden />
        ログインなしのデモ表示
      </p>
    );
  }
  const { displayName } = await requireApprovedAccess();
  return (
    <div className="flex items-center gap-2">
      <span aria-hidden className="grid size-8 shrink-0 place-items-center rounded-full bg-secondary text-sm font-medium text-secondary-foreground">
        {Array.from(displayName)[0]}
      </span>
      <p className="min-w-0 flex-1 truncate text-sm font-medium" title={displayName}>
        {displayName}
      </p>
      <form action={logOut}>
        <Button type="submit" variant="ghost" size="sm">
          <LogOut aria-hidden />
          ログアウト
        </Button>
      </form>
    </div>
  );
}
