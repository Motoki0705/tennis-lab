import { Skeleton } from "@/components/ui/skeleton";

import { MenuButton } from "./top-bar";

/** The match page while it loads: the bar with the menu, the dark stage and the text, each already in its place. */
export function MatchLoading() {
  return (
    <div className="match-frame">
      <div data-analysis-bar className="sticky top-0 z-30 flex h-(--bar-h) items-center gap-1 border-b bg-background px-1.5 lg:gap-3 lg:px-3">
        <MenuButton />
        <Skeleton className="h-5 w-40 rounded-md" />
      </div>
      <div className="wide:grid wide:grid-cols-[minmax(0,1fr)_var(--panel-w)]">
        <div className="grid h-(--stage-h) place-items-center border-b wide:h-[calc(100svh-var(--bar-h))] wide:border-b-0">
          <p role="status" className="text-sm text-muted-foreground">試合を読み込んでいます</p>
        </div>
        <div aria-hidden className="flex flex-col gap-4 px-4 pt-5 sm:px-6 wide:border-l wide:px-5">
          <Skeleton className="h-9 w-full rounded-full" />
          <Skeleton className="h-28 w-full rounded-2xl" />
          <Skeleton className="h-28 w-full rounded-2xl" />
          <Skeleton className="h-64 w-full rounded-2xl" />
        </div>
      </div>
    </div>
  );
}
