import type { PlayerCard } from "@/lib/analysis/players";
import { cn } from "@/lib/utils";

const SIZE = { xs: "size-4.5 text-[10px]", sm: "size-7 text-xs", md: "size-9 text-sm", lg: "size-14 text-xl" } as const;

/**
 * Initial on the pair colour. Pair A is a circle, pair B a rounded square, so
 * the pair never depends on colour alone; a player without a pair is grey.
 */
export function PlayerAvatar({ player, size = "md", className }: { player: PlayerCard; size?: keyof typeof SIZE; className?: string }) {
  return (
    <span
      aria-hidden
      data-side={player.side ?? "unknown"}
      className={cn(
        "inline-grid shrink-0 place-items-center font-semibold text-white select-none",
        SIZE[size],
        player.side === "A" && "rounded-full bg-side-a",
        player.side === "B" && "rounded-[30%] bg-side-b",
        player.side === null && "rounded-full bg-muted-foreground",
        className,
      )}
    >
      {player.initial}
    </span>
  );
}
