import type { SideId } from "@/lib/contract/types";
import { cn } from "@/lib/utils";

/** Side marker: colour plus the letter, so identity never relies on colour alone. */
export function SideChip({ side, className }: { side: SideId; className?: string }) {
  return (
    <span
      role="img"
      aria-label={`ペア${side}`}
      className={cn(
        "inline-grid size-5 shrink-0 place-items-center rounded-md text-[11px] font-bold text-white",
        side === "A" ? "bg-side-a" : "bg-side-b",
        className,
      )}
    >
      {side}
    </span>
  );
}
