import type { LucideIcon } from "lucide-react";
import type { ReactNode } from "react";

import { CourtBackdrop } from "@/components/court/court-backdrop";

/** Centred message for the right side when there is no screen to show. */
export function EmptyScreen({ icon: Icon, title, children }: { icon: LucideIcon; title: string; children: ReactNode }) {
  return (
    <div className="relative isolate grid min-h-[calc(100svh-3.5rem)] place-items-center overflow-hidden lg:min-h-svh">
      <CourtBackdrop className="-z-10" />
      <div className="flex max-w-md flex-col items-center gap-4 px-6 py-16 text-center [word-break:auto-phrase]">
        <span aria-hidden className="grid size-12 place-items-center rounded-2xl bg-secondary text-secondary-foreground">
          <Icon className="size-6" />
        </span>
        <h1 className="text-xl font-bold tracking-tight sm:text-2xl">{title}</h1>
        {children}
      </div>
    </div>
  );
}
