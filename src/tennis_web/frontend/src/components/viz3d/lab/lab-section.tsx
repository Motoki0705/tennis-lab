import type { ReactNode } from "react";

/** A titled block of the lab with a short note on what to check. */
export function LabSection({ title, note, controls, children }: { title: string; note: ReactNode; controls?: ReactNode; children: ReactNode }) {
  return (
    <section className="flex flex-col gap-3" aria-label={title}>
      <div className="flex flex-col gap-1">
        <h2 className="text-lg font-semibold">{title}</h2>
        <p className="max-w-3xl text-sm text-muted-foreground">{note}</p>
      </div>
      {controls && <div className="flex flex-wrap items-center gap-2">{controls}</div>}
      {children}
    </section>
  );
}
