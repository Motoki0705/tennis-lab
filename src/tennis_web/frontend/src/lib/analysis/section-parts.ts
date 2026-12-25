/**
 * The part of a section that is chosen for a player. The choice stays while
 * the person compares players, so it is read against each player's own data: a
 * part this player does not have is not chosen. The section and the stage both
 * read it here, so they always show the same shots.
 */
import { SERVE_SIDES } from "@/lib/contract/serve-analysis";
import { type FormationAnalysis, formationKeyText } from "./formation";
import { KEY_NUMBERS } from "./key-numbers";
import type { AnalysisPage } from "./page-model";
import { DEPTH_ZONES } from "./placement";
import type { PlayerCard } from "./players";
import { IMPORTANCES } from "./pressure";
import type { SectionId } from "./sections";
import { cellKey } from "./shot-grid";

/** The arrangement the section opens with: the one with the most misses when it stands out, else the most frequent. */
function openingFormation({ groups, mostMisses }: FormationAnalysis): string | null {
  return mostMisses ?? (groups.length > 0 ? formationKeyText(groups[0].key) : null);
}

/** `wanted` is what the person chose last in the section, for whichever player; null when they chose nothing. */
export function chosenPart(page: AnalysisPage, player: PlayerCard, section: SectionId, wanted: string | null): string | null {
  const { keyNumbers, losses, grid, formation, pressure, serve, placement } = page.byPlayer[player.id];
  const among = (parts: readonly string[]) => (wanted !== null && parts.includes(wanted) ? wanted : null);
  switch (section) {
    case "key-numbers": {
      const shown = KEY_NUMBERS.filter(({ id }) => keyNumbers[id] !== null).map(({ id }) => id);
      return among(shown) ?? shown[0] ?? null;
    }
    case "losses": return among(losses.kinds.map(({ kind }) => kind));
    case "shots": return among((grid?.rows ?? []).flatMap(({ cells }) => cells).filter(({ n }) => n > 0).map(cellKey));
    case "formation": return formation && (among(formation.groups.map(({ key }) => formationKeyText(key))) ?? openingFormation(formation));
    case "pressure": return among(IMPORTANCES.filter((id) => pressure.ownErrors[id].m > 0));
    case "serve": return among(SERVE_SIDES.filter((side) => serve.sides[side].firstIn.n > 0 || serve.sides[side].won.n > 0));
    case "placement": return among(DEPTH_ZONES.filter((zone) => placement.depth[zone] > 0));
    // The form section's choice has several parts; `formStudy` reads each of them this way.
    case "form": return wanted;
    case "flow": case "points": return null;
  }
}
