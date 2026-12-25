import { ListVideo } from "lucide-react";
import type { ReactNode } from "react";

import { type SectionId, sectionAnchor } from "@/lib/analysis/sections";
import { cn } from "@/lib/utils";

import type { DrawerItem, OpenDrawer } from "./drawer-state";

/** One small marker per section, shown when any value in it used an estimated input. */
function EstimateMarker() {
  return (
    <span
      className="inline-flex shrink-0 items-center rounded-full bg-white/7 px-2 py-0.5 text-[11px] font-normal text-muted-foreground"
      title="この節の値の一部は、映像から推定した入力を使っています。"
    >
      推定を含む
    </span>
  );
}

/** A page section with its jump anchor. The heading takes focus after a jump. */
export function AnalysisSection({ id, title, estimated = false, aside, children }: {
  id: SectionId;
  title: string;
  estimated?: boolean;
  /** Short text at the right of the heading, e.g. a count. */
  aside?: ReactNode;
  children: ReactNode;
}) {
  const anchor = sectionAnchor(id);
  return (
    <section id={anchor} data-analysis-section={id} aria-labelledby={`${anchor}-heading`}
      className="@container flex scroll-mt-[calc(var(--bar-h)+var(--stage-h)+var(--chips-h)+1rem)] flex-col gap-3">
      <div className="flex flex-wrap items-center gap-x-2.5 gap-y-1">
        <h2 id={`${anchor}-heading`} tabIndex={-1} className="text-xl leading-tight font-bold outline-none">{title}</h2>
        {estimated && <EstimateMarker />}
        {aside && <span className="ml-auto shrink-0 text-xs text-muted-foreground">{aside}</span>}
      </div>
      {children}
    </section>
  );
}

/** The surface of a chart or a card on the page. */
export const SURFACE = "rounded-2xl bg-card";
/** How a part of a chart that puts its shots on the stage looks, chosen or not. */
export const PART = "outline-none transition-colors hover:bg-white/8 focus-visible:ring-3 focus-visible:ring-ring/60 motion-reduce:transition-none";
export const CHOSEN = "ring-2 ring-primary ring-inset";

/** Said in place of a chart that has nothing to show. */
export function EmptyNote({ children }: { children: ReactNode }) {
  return <p className={cn(SURFACE, "p-4 text-sm text-muted-foreground")}>{children}</p>;
}

/** Under a chart: the chosen part in words, and its points as a list to watch one by one. */
export function PartRow({ label, detail, title, items, open }: {
  label: string;
  detail: string;
  /** Heading of the list. */
  title: string;
  items: readonly DrawerItem[];
  open: OpenDrawer;
}) {
  return (
    <div className="flex min-h-11 items-center gap-3 rounded-2xl bg-white/5 py-1.5 pr-1.5 pl-4" data-testid="part-row">
      <p className="min-w-0 flex-1 text-[13px] leading-snug" aria-live="polite">
        <span className="font-medium">{label}</span> <span className="text-muted-foreground">{detail}</span>
      </p>
      {items.length > 0 && (
        <button type="button" onClick={() => open({ kind: "list", list: { title, items: [...items] } })}
          className="inline-flex h-10 shrink-0 items-center gap-1.5 rounded-xl bg-white/9 px-3 text-[13px] font-medium outline-none hover:bg-white/15 focus-visible:ring-3 focus-visible:ring-ring/60">
          <ListVideo className="size-4" aria-hidden />ポイントで見る
        </button>
      )}
    </div>
  );
}
