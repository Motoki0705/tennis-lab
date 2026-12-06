import { STAGE } from "@/lib/viz3d/palette";

/** What the pointer is over, shown in a corner of the canvas (it never covers the item). */
export function HoverNote({ title, details = [] }: { title: string; details?: readonly { label: string; value: string }[] }) {
  return (
    <div
      className="pointer-events-none absolute right-2 bottom-2 max-w-[min(18rem,70%)] rounded-lg bg-black/60 px-3 py-2 text-xs backdrop-blur-sm"
      style={{ color: STAGE.ink }}
      data-testid="hover-note"
    >
      <p className="font-medium">{title}</p>
      {details.length > 0 && (
        <p className="mt-0.5 tabular-nums" style={{ color: STAGE.inkSecondary }}>
          {details.map((d) => `${d.label} ${d.value}`).join("・")}
        </p>
      )}
    </div>
  );
}
