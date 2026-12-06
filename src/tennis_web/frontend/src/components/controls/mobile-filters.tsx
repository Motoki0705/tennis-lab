"use client";

import { ChevronDown, SlidersHorizontal } from "lucide-react";
import { useId, useState, type ReactNode } from "react";

import { cn } from "@/lib/utils";

/** Keeps the filters in reach on phones and visible beside the content on wider screens. */
export function MobileFilters({ selection, children }: { selection: string; children: ReactNode }) {
  const [expanded, setExpanded] = useState(false);
  const id = useId();
  return (
    <div className="max-sm:rounded-xl max-sm:border max-sm:bg-card">
      <button
        type="button"
        aria-expanded={expanded}
        aria-controls={id}
        onClick={() => setExpanded((value) => !value)}
        className="flex min-h-11 w-full items-center gap-2 rounded-xl px-3 text-left text-sm font-medium focus-visible:ring-2 focus-visible:ring-inset sm:hidden"
      >
        <SlidersHorizontal aria-hidden className="size-4 shrink-0 text-muted-foreground" />
        <span className="shrink-0">絞り込み</span>
        <span className="ml-auto min-w-0 truncate text-xs text-muted-foreground">{selection}</span>
        <ChevronDown aria-hidden className={cn("size-4 shrink-0 transition-transform motion-reduce:transition-none", expanded && "rotate-180")} />
      </button>
      <div id={id} className={cn("flex-col gap-4 max-sm:border-t max-sm:p-3", expanded ? "flex" : "hidden sm:flex")}>
        {children}
      </div>
    </div>
  );
}
