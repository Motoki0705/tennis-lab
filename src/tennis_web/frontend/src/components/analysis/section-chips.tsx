"use client";

import { ChevronDown, ChevronUp } from "lucide-react";
import { type Ref, useEffect, useRef } from "react";

import { ANALYSIS_SECTIONS, type SectionId } from "@/lib/analysis/sections";
import { cn } from "@/lib/utils";

/** Where to jump on the page. The section being read is marked current and kept in view in the row. */
export function SectionChips({ ref, active, onJump, stageClosed, onStage }: {
  ref: Ref<HTMLElement>;
  active: SectionId | null;
  onJump: (id: SectionId) => void;
  stageClosed: boolean;
  onStage: () => void;
}) {
  const row = useRef<HTMLUListElement>(null);
  useEffect(() => {
    const list = row.current;
    const chip = list?.querySelector<HTMLElement>('[aria-current="true"]');
    if (!list || !chip) return;
    const bounds = list.getBoundingClientRect();
    const box = chip.getBoundingClientRect();
    if (box.right > bounds.right - 24) list.scrollLeft += box.right - bounds.right + 40;
    else if (box.left < bounds.left + 24) list.scrollLeft -= bounds.left - box.left + 40;
  }, [active]);
  return (
    <nav ref={ref} aria-label="節へ移動" className="sticky top-[calc(var(--bar-h)+var(--stage-h))] z-20 flex h-(--chips-h) items-center gap-1 border-b bg-background/92 pr-1 backdrop-blur supports-[backdrop-filter]:bg-background/80 wide:pr-0">
      <ul ref={row} className="flex min-w-0 flex-1 gap-1 overflow-x-auto px-3 [mask-image:linear-gradient(to_right,transparent,black_0.75rem,black_calc(100%-1.5rem),transparent)] [scrollbar-width:none] wide:px-4 [&::-webkit-scrollbar]:hidden">
        {ANALYSIS_SECTIONS.map((section) => (
          <li key={section.id} className="shrink-0">
            <button
              type="button"
              aria-current={section.id === active ? "true" : undefined}
              onClick={() => onJump(section.id)}
              className={cn(
                "relative flex h-9 items-center rounded-full px-3 text-[13px] whitespace-nowrap transition-colors outline-none focus-visible:ring-3 focus-visible:ring-ring/50 focus-visible:ring-inset motion-reduce:transition-none",
                "after:absolute after:inset-x-0 after:-inset-y-1",
                section.id === active ? "bg-foreground font-medium text-background" : "text-muted-foreground hover:bg-muted hover:text-foreground",
              )}
            >
              {section.chip}
            </button>
          </li>
        ))}
      </ul>
      <button
        type="button"
        onClick={onStage}
        aria-expanded={!stageClosed}
        aria-controls="stage"
        className="flex h-11 shrink-0 items-center gap-0.5 rounded-full px-2.5 text-xs text-muted-foreground outline-none hover:text-foreground focus-visible:ring-3 focus-visible:ring-ring/50 wide:hidden"
      >
        <span className="font-numeric">3D</span>
        {stageClosed ? <ChevronDown className="size-4" aria-label="を開く" /> : <ChevronUp className="size-4" aria-label="をたたむ" />}
      </button>
    </nav>
  );
}
