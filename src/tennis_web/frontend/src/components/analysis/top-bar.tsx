"use client";

import { Menu } from "lucide-react";

import { useAppShell } from "@/components/app/app-shell";
import { RADIO_FOCUS, useRovingRadios } from "@/components/controls/roving-radios";
import type { AnalysisPage } from "@/lib/analysis/page-model";
import { type PlayerCard, RELATION_LABEL, relation } from "@/lib/analysis/players";
import { formatDate } from "@/lib/format";
import { cn } from "@/lib/utils";

import { PlayerAvatar } from "./player-avatar";

const CHECKED: Record<"A" | "B" | "none", string> = {
  A: "bg-side-a-soft ring-side-a/70",
  B: "bg-side-b-soft ring-side-b/70",
  none: "bg-muted ring-foreground/40",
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
    <div role="radiogroup" aria-label="振り返る選手" className="grid min-w-0 flex-1 grid-cols-4 gap-0.5 sm:gap-1 lg:flex lg:flex-none lg:gap-1.5">
      {players.map((player) => {
        const checked = player.id === selected.id;
        return (
          <button
            key={player.id}
            type="button"
            {...radio(player.id)}
            data-player={player.id}
            className={cn(
              "flex h-12 min-w-0 flex-col items-center justify-center gap-0.5 rounded-xl px-1 text-center transition-colors motion-reduce:transition-none lg:h-11 lg:max-w-48 lg:flex-row lg:gap-2 lg:pr-3 lg:pl-1.5 lg:text-left",
              RADIO_FOCUS,
              checked ? cn("ring-1", CHECKED[player.side ?? "none"]) : "hover:bg-muted",
            )}
          >
            <PlayerAvatar player={player} size="sm" />
            <span className="flex w-full min-w-0 flex-col leading-tight">
              <span className={cn("truncate text-[11px] lg:text-[13px]", checked ? "font-semibold" : "text-foreground/80")}>{player.name}</span>
              {/* On a phone the avatar's colour and shape give the pair. */}
              <span className="sr-only truncate text-[11px] text-muted-foreground lg:not-sr-only">{RELATION_LABEL[relation(selected, player)]}</span>
            </span>
          </button>
        );
      })}
    </div>
  );
}

export function MenuButton() {
  const { openSidebar } = useAppShell();
  return (
    <button
      type="button"
      aria-label="メニューを開く"
      aria-haspopup="dialog"
      onClick={(event) => openSidebar(event.currentTarget)}
      className="grid size-10 shrink-0 place-items-center rounded-full text-muted-foreground outline-none hover:bg-muted hover:text-foreground focus-visible:ring-3 focus-visible:ring-ring/50 lg:size-11"
    >
      <Menu className="size-5" aria-hidden />
    </button>
  );
}

/** The games of both pairs, as on a scoreboard. */
function Score({ page }: { page: AnalysisPage }) {
  const { games, winner } = page.match.result;
  return (
    <p className="font-numeric flex shrink-0 items-stretch overflow-hidden rounded-lg bg-white/7 text-lg leading-none font-semibold lg:text-xl" data-testid="match-score">
      <span className="sr-only">{`ペアA ${games?.A ?? "不明"}、ペアB ${games?.B ?? "不明"}${winner ? `、ペア${winner}の勝ち` : ""}`}</span>
      {(["A", "B"] as const).map((side) => (
        <span key={side} aria-hidden className={cn("flex w-7 flex-col items-center justify-end gap-1 pt-2 lg:w-9", side === "B" && "border-l border-background", winner !== null && winner !== side && "text-muted-foreground")}>
          {games?.[side] ?? "–"}
          <span className={cn("h-0.75 w-full", side === "A" ? "bg-side-a" : "bg-side-b")} />
        </span>
      ))}
    </p>
  );
}

/** The bar on top of the match: the menu, which match, its score, and whose numbers are shown. */
export function TopBar({ page, selected, onSelect, inert }: { page: AnalysisPage; selected: PlayerCard | null; onSelect: (playerId: string) => void; inert: boolean }) {
  const { match } = page;
  return (
    <header data-analysis-bar inert={inert} className="sticky top-0 z-30 flex h-(--bar-h) items-center gap-1 border-b bg-background px-1.5 lg:gap-3 lg:px-3">
      <MenuButton />
      <div className={cn("min-w-0", selected ? "hidden lg:block lg:flex-1" : "flex-1")}>
        <p className="truncate text-sm font-semibold">{match.title}</p>
        <p className="truncate text-[11px] text-muted-foreground">{formatDate(match.playedOn)}{match.venue && ` · ${match.venue}`}{match.isDemo && " · デモデータ"}</p>
      </div>
      <div className="order-last mr-1 lg:order-none lg:mr-0"><Score page={page} /></div>
      {selected && <PlayerSwitcher players={page.players} selected={selected} onSelect={onSelect} />}
    </header>
  );
}
