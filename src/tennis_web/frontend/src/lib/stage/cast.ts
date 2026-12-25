/** Who stands on the stage and how each figure is dressed. */
import type { PlayerCard } from "@/lib/analysis/players";

import { PAIR_COLOR, STAGE } from "./palette";

/** Plain sportswear in flat colours: a figure shows a pair and a player of it, never a likeness. */
export interface Outfit {
  shirt: string;
  shorts: string;
  skin: string;
  socks: string;
  shoes: string;
  hair: string;
}

const LIGHT = "#eef3f6";
const DARK = "#27343c";
const BODY = { skin: "#9db0b9", socks: LIGHT, hair: "#26323a" };

/**
 * The first player of a pair wears a shirt in the pair's colour, the second
 * one shorts in it, so four players stay apart from any side. The selected
 * player's shoes have the accent colour.
 */
export function outfitOf(player: Pick<PlayerCard, "side" | "slot"> | null, selected: boolean): Outfit {
  const shoes = selected ? STAGE.accent : DARK;
  if (player === null || player.side === null) return { ...BODY, shirt: "#6d7d84", shorts: DARK, shoes };
  const color = PAIR_COLOR[player.side];
  return player.slot === 2 ? { ...BODY, shirt: LIGHT, shorts: color, shoes } : { ...BODY, shirt: color, shorts: DARK, shoes };
}
