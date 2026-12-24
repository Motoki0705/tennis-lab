import { StageBackdrop } from "@/components/court/court-backdrop";
import { Skeleton } from "@/components/ui/skeleton";

import { MenuButton } from "./top-bar";

/** The match page while it loads: the bar with the menu, the court and the text, each already in its place. */
export function MatchLoading() {
  return (
    <div className="match-frame">
      <div data-analysis-bar className="sticky top-0 z-30 flex h-(--bar-h) items-center gap-1 border-b bg-background px-1.5 lg:gap-3 lg:px-3">
        <MenuButton />
        <Skeleton className="h-5 w-40 rounded-md" />
      </div>
      <div className="wide:grid wide:grid-cols-[minmax(0,1fr)_var(--panel-w)]">
        <div className="relative h-(--stage-h) border-b wide:h-[calc(100svh-var(--bar-h))] wide:border-b-0">
          <StageBackdrop />
          <p role="status" className="absolute inset-x-0 bottom-4 text-center text-sm text-muted-foreground wide:bottom-8">試合を読み込んでいます</p>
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
