"use client";

import type { PlayerCard } from "@/lib/analysis/players";
import type { AnalysisPage } from "@/lib/analysis/page-model";
import { cn } from "@/lib/utils";
import { PlayerAvatar } from "./player-avatar";

/**
 * Shown until someone is chosen: the page never picks a player by itself.
 * Players are grouped by pair; a placeholder name says the name is not registered.
 */
export function PlayerChooser({ page, reason, onChoose }: {
  page: AnalysisPage;
  reason: "no-choice" | "unknown-player";
  onChoose: (playerId: string) => void;
}) {
  const groups = [
    ...page.match.sides.map((side) => ({ key: side.id, label: `ペア${side.id}`, players: page.players.filter((p) => p.side === side.id) })),
    { key: "none", label: "ペア不明", players: page.players.filter((p) => p.side === null) },
  ].filter(({ players }) => players.length > 0);
  return (
    <section aria-labelledby="chooser-heading" className="flex flex-col gap-4 rounded-2xl border bg-card p-4 sm:p-6">
      <div>
        <h2 id="chooser-heading" className="text-xl font-semibold">誰の振り返りをしますか？</h2>
        <p className="mt-1 text-sm text-muted-foreground">
          {reason === "unknown-player"
            ? "リンクの選手はこの試合に出ていません。表示する選手を選んでください。"
            : "選んだ選手の数値だけを表示します。あとから上のボタンで切り替えられます。"}
        </p>
      </div>
      <div className="grid gap-4 md:grid-cols-2">
        {groups.map((group) => (
          <div key={group.key} className="flex flex-col gap-2">
            <h3 className="text-xs font-medium text-muted-foreground">{group.label}</h3>
            <ul className="grid grid-cols-2 gap-2">
              {group.players.map((player) => (
                <li key={player.id}>
                  <ChooserCard player={player} onChoose={onChoose} />
                </li>
              ))}
            </ul>
          </div>
        ))}
      </div>
    </section>
  );
}

function ChooserCard({ player, onChoose }: { player: PlayerCard; onChoose: (playerId: string) => void }) {
  return (
    <button
      type="button"
      onClick={() => onChoose(player.id)}
      data-player-name={player.name}
      className={cn(
        "flex min-h-28 w-full flex-col items-center justify-center gap-2 rounded-2xl border-2 bg-background p-3 text-center transition-colors outline-none hover:bg-muted focus-visible:ring-3 focus-visible:ring-ring/50 motion-reduce:transition-none",
        player.side === "A" && "hover:border-side-a",
        player.side === "B" && "hover:border-side-b",
      )}
    >
      <PlayerAvatar player={player} size="lg" />
      <span className="flex flex-col">
        <span className="text-sm font-semibold">{player.name}</span>
        {player.isPlaceholder && <span className="text-[11px] text-muted-foreground">名前は未登録</span>}
      </span>
    </button>
  );
}
