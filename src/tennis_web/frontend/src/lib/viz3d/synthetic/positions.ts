/**
 * Synthetic positions of the four players at fixed moments of each demo point
 * (#3611 is expected to return rows like these). A typical doubles formation
 * with noise; on lost points the back player is pulled wider and deeper so the
 * comparison has something to show. Nothing here comes from a real match.
 */
import type { MatchDetail, SideId } from "@/lib/contract/types";
import { createRng } from "@/lib/demo/random";

import { positionQuality } from "../adapters";
import type { MissingCount } from "../missing";
import { pointLink } from "../point-link";
import type { PositionSample } from "../positions";

export const POSITION_PHASES = [
  // Ids of `PositionPhase` in PR #3631 (#3611); the synthetic shot_contact is the return only.
  { id: "serve_contact", label: "サーブの打点" },
  { id: "shot_contact", label: "レシーブの打点" },
  { id: "point_end", label: "ポイントの終わり" },
] as const;

export type PositionPhase = (typeof POSITION_PHASES)[number]["id"];

const MISSING_REASONS = ["選手が隠れて見えない", "追跡が途切れた"] as const;

export interface SyntheticPositions {
  samples: (PositionSample & { phase: PositionPhase })[];
  /** Positions that could not be given, per phase: a view shows the count of the phase it draws. */
  missing: Record<PositionPhase, MissingCount[]>;
}

export function syntheticPositions(match: MatchDetail, seed = 3611): SyntheticPositions {
  const rng = createRng(seed);
  const samples: SyntheticPositions["samples"] = [];
  const missing = Object.fromEntries(POSITION_PHASES.map((p) => [p.id, new Map<string, number>()])) as Record<
    PositionPhase,
    Map<string, number>
  >;
  for (const point of match.points) {
    for (const phase of POSITION_PHASES) {
      for (const side of ["A", "B"] as const) {
        const players = match.sides.find((s) => s.id === side)?.players ?? [];
        const outcome =
          point.winner?.status === "confirmed" ? (point.winner.side === side ? "won" : "lost") : "unresolved";
        players.forEach((player, i) => {
          if (rng.chance(0.05)) {
            const reason = rng.pick(MISSING_REASONS);
            missing[phase.id].set(reason, (missing[phase.id].get(reason) ?? 0) + 1);
            return;
          }
          const front = (player.role ?? (i === 0 ? "front" : "back")) === "front";
          const p = place(rng, side, front, phase.id, outcome === "lost");
          samples.push({
            id: `${point.id}-${phase.id}-${player.id}`,
            side,
            playerId: player.id,
            x: p.x,
            y: p.y,
            // A few positions do not say whether they were observed (`quality.observed: null` in the API).
            quality: positionQuality(rng.chance(0.82) ? true : rng.chance(0.75) ? false : null),
            group: outcome,
            label: `第${point.index}ポイント ${phase.label} ${player.displayName}`,
            point: pointLink(point),
            phase: phase.id,
          });
        });
      }
    }
  }
  const counts = (m: Map<string, number>) => [...m].map(([reason, count]) => ({ reason, count }));
  return {
    samples,
    missing: Object.fromEntries(POSITION_PHASES.map((p) => [p.id, counts(missing[p.id])])) as Record<PositionPhase, MissingCount[]>,
  };
}

function place(rng: ReturnType<typeof createRng>, side: SideId, front: boolean, phase: PositionPhase, lost: boolean) {
  const end = side === "A" ? -1 : 1;
  const gauss = () => (rng.next() + rng.next() + rng.next() - 1.5) * 1.2;
  if (front) {
    const depth = phase === "serve_contact" ? 3.2 : phase === "shot_contact" ? 2.6 : 2.2;
    return {
      x: gauss() * 1.4 + (lost ? 0.8 : 0),
      y: end * Math.max(0.8, depth + gauss() * 0.9 + (lost ? 1.6 : 0)),
    };
  }
  const depth = phase === "serve_contact" ? 12.4 : 11.6;
  return {
    x: gauss() * (lost ? 2.6 : 1.6) + (lost ? -1.0 : 0),
    y: end * (depth + gauss() * 0.8 + (lost ? 1.2 : 0)),
  };
}
