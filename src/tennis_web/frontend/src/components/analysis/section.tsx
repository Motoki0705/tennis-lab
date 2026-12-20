import type { ReactNode } from "react";

import { sectionAnchor, type SectionId } from "@/lib/analysis/sections";
import { cn } from "@/lib/utils";

/** One small marker per section, shown when any value in it used an estimated input. */
export function EstimateMarker() {
  return (
    <span
      className="inline-flex items-center rounded-full border border-dashed px-2 py-0.5 text-[11px] font-normal text-muted-foreground"
      title="この節の値の一部は、映像から推定した入力を使っています。"
    >
      推定を含む
    </span>
  );
}

/** A page section with its jump anchor. The heading takes focus after a jump. */
export function AnalysisSection({ id, title, estimated = false, aside, children, className }: {
  id: SectionId;
  title: string;
  estimated?: boolean;
  /** Short text at the right of the heading, e.g. a count. */
  aside?: ReactNode;
  children: ReactNode;
  className?: string;
}) {
  const anchor = sectionAnchor(id);
  return (
    <section id={anchor} data-analysis-section={id} aria-labelledby={`${anchor}-heading`}
      className={cn("flex scroll-mt-[calc(var(--analysis-bar-h,0px)+1rem)] flex-col gap-3", className)}>
      <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
        <h2 id={`${anchor}-heading`} tabIndex={-1} className="text-lg font-semibold outline-none">{title}</h2>
        {estimated && <EstimateMarker />}
        {aside && <span className="ml-auto text-xs text-muted-foreground">{aside}</span>}
      </div>
      {children}
    </section>
  );
}
