import type { LucideIcon } from "lucide-react";
import type { ReactNode } from "react";

/** Centred message for the right side when there is no screen to show. */
export function EmptyScreen({ icon: Icon, title, children }: { icon: LucideIcon; title: string; children: ReactNode }) {
  return (
    <div className="mx-auto flex min-h-[calc(100svh-3.5rem)] max-w-md flex-col items-center justify-center gap-4 px-6 py-16 text-center [word-break:auto-phrase] lg:min-h-svh">
      <span aria-hidden className="grid size-12 place-items-center rounded-2xl bg-secondary text-secondary-foreground">
        <Icon className="size-6" />
      </span>
      <h1 className="text-xl font-bold tracking-tight sm:text-2xl">{title}</h1>
      {children}
    </div>
  );
}
