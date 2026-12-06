import type { PlayerRef } from "@/lib/contract/types";
import { playerSubject } from "@/lib/contract/metric-subject";

export function PlayerPicker({ players, value, onChange }: {
  players: readonly PlayerRef[];
  value: string | null;
  onChange: (playerId: string | null) => void;
}) {
  if (!players.length) return null;
  return (
    <label className="flex min-w-0 flex-col gap-1.5 text-xs font-medium text-muted-foreground">
      選手
      <select
        className="min-h-11 max-w-full rounded-lg border bg-card px-2.5 text-sm font-medium text-foreground"
        value={value === null ? "" : playerSubject(value)}
        onChange={(event) => onChange(players.find((player) => playerSubject(player.id) === event.target.value)?.id ?? null)}
      >
        <option value="">ペア全体</option>
        {players.map((player) => (
          <option key={player.id} value={playerSubject(player.id)}>{player.displayName}</option>
        ))}
      </select>
    </label>
  );
}
