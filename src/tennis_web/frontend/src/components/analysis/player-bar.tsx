"use client";

import { Menu } from "lucide-react";
import { useEffect, useRef, type Ref } from "react";

import { useAppShell } from "@/components/app/app-shell";
import { RADIO_FOCUS, useRovingRadios } from "@/components/controls/segmented";
import { RELATION_LABEL, relation, type PlayerCard } from "@/lib/analysis/players";
import { IMPLEMENTED_SECTIONS, type ImplementedSectionId } from "@/lib/analysis/sections";
import { cn } from "@/lib/utils";
import { PlayerAvatar } from "./player-avatar";

const SELECTED: Record<"A" | "B" | "none", string> = {
  A: "border-side-a bg-side-a-soft",
  B: "border-side-b bg-side-b-soft",
  none: "border-foreground/40 bg-muted",
};

/**
 * The four players as one radio group: Tab enters at the selected player,
 * arrow keys (wrapping), Home and End switch and move the focus together.
 * Each entry says how the player relates to the selected one.
 */
export function PlayerSwitcher({ players, selected, onSelect }: {
  players: readonly PlayerCard[];
  selected: PlayerCard;
  onSelect: (playerId: string) => void;
}) {
  const radio = useRovingRadios(players.map(({ id }) => id), selected.id, onSelect);
  return (
    <div role="radiogroup" aria-label="振り返る選手" className="grid grid-cols-4 gap-1.5 lg:flex lg:gap-2">
      {players.map((player) => {
        const checked = player.id === selected.id;
        const context = RELATION_LABEL[relation(selected, player)];
        return (
          <button
            key={player.id}
            type="button"
            {...radio(player.id)}
            data-player={player.id}
            className={cn(
              "flex min-h-11 min-w-0 flex-col items-center gap-0.5 rounded-xl border-2 px-1 py-1 text-center transition-colors motion-reduce:transition-none lg:min-w-40 lg:flex-row lg:gap-2 lg:px-2.5 lg:text-left",
              RADIO_FOCUS,
              checked ? SELECTED[player.side ?? "none"] : "border-transparent hover:bg-muted",
            )}
          >
            <PlayerAvatar player={player} size="sm" />
            <span className="flex w-full min-w-0 flex-col leading-tight">
              <span className={cn("truncate text-[11px] lg:text-sm", checked ? "font-semibold" : "font-medium")}>{player.name}</span>
              {/* On a phone the avatar's colour and shape give the pair; the line keeps the relation. */}
              <span className="truncate text-[10px] text-muted-foreground lg:text-[11px]">
                <span className="hidden lg:inline">{player.side ? `ペア${player.side}・` : ""}</span>{context}
              </span>
            </span>
          </button>
        );
      })}
    </div>
  );
}

/** Section jump chips; the section in view is marked current and kept in view in the row. */
function SectionChips({ active, onJump }: { active: ImplementedSectionId | null; onJump: (id: ImplementedSectionId) => void }) {
  const rowRef = useRef<HTMLUListElement>(null);
  useEffect(() => {
    const row = rowRef.current;
    const chip = row?.querySelector<HTMLElement>('[aria-current="true"]');
    if (!row || !chip) return;
    const bounds = row.getBoundingClientRect();
    const box = chip.getBoundingClientRect();
    if (box.right > bounds.right) row.scrollLeft += box.right - bounds.right + 8;
    else if (box.left < bounds.left) row.scrollLeft -= bounds.left - box.left + 8;
  }, [active]);
  return (
    <ul ref={rowRef} className="flex min-w-0 flex-1 gap-1 overflow-x-auto [scrollbar-width:none] [&::-webkit-scrollbar]:hidden">
      {IMPLEMENTED_SECTIONS.map((section) => (
        <li key={section.id} className="shrink-0">
          <button
            type="button"
            aria-current={section.id === active ? "true" : undefined}
            onClick={() => onJump(section.id)}
            className={cn(
              "relative flex h-9 items-center rounded-full px-3 text-xs whitespace-nowrap transition-colors outline-none focus-visible:ring-3 focus-visible:ring-ring/50 motion-reduce:transition-none",
              "after:absolute after:-inset-y-1 after:inset-x-0",
              section.id === active ? "bg-foreground font-medium text-background" : "bg-muted text-muted-foreground hover:text-foreground",
            )}
          >
            {section.chip}
          </button>
        </li>
      ))}
    </ul>
  );
}

function MenuButton() {
  const { openSidebar } = useAppShell();
  return (
    <button
      type="button"
      aria-label="メニューを開く"
      aria-haspopup="dialog"
      onClick={(event) => openSidebar(event.currentTarget)}
      className="relative grid size-9 shrink-0 place-items-center rounded-full text-muted-foreground outline-none after:absolute after:-inset-1 hover:bg-muted focus-visible:ring-3 focus-visible:ring-ring/50 lg:hidden"
    >
      <Menu className="size-4" aria-hidden />
    </button>
  );
}

/**
 * The sticky bar of the match page: who is shown, and where to jump. On a
 * phone the app's own header scrolls away, so the menu button rides here.
 */
export function PlayerBar({ ref, players, selected, onSelect, activeSection, onJump }: {
  ref: Ref<HTMLDivElement>;
  players: readonly PlayerCard[];
  selected: PlayerCard;
  onSelect: (playerId: string) => void;
  activeSection: ImplementedSectionId | null;
  onJump: (id: ImplementedSectionId) => void;
}) {
  return (
    <div
      ref={ref}
      data-analysis-bar
      className="sticky top-0 z-20 -mx-4 flex flex-col gap-1.5 border-b bg-background/90 px-3 py-2 backdrop-blur supports-[backdrop-filter]:bg-background/75 sm:-mx-6 sm:px-6"
    >
      <PlayerSwitcher players={players} selected={selected} onSelect={onSelect} />
      <nav aria-label="節へ移動" className="flex items-center gap-1">
        <MenuButton />
        <SectionChips active={activeSection} onJump={onJump} />
      </nav>
    </div>
  );
}
