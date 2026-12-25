/**
 * Where a player's shots (serves excluded) landed, from the `/shots` rows
 * attributed to the player by `practicalShotPopulation`. The depth share
 * counts the landings called in, by thirds of the half court (`depthZone`).
 */
import { practicalShotPopulation } from "@/lib/contract/shot-analysis";
import type { LandingCall, ShotAnalysisRow, ShotRole, SideId } from "@/lib/contract/types";
import { depthZone, facingUp, type DepthZone } from "@/lib/court/geometry";
import type { CountedResult } from "@/lib/format";

export const DEPTH_ZONES = ["short", "middle", "deep"] as const satisfies readonly DepthZone[];

const OUT: readonly (CountedResult | null)[] = ["out_long", "out_wide", "out_both"];

/**
 * The call of a landing as the page draws, names and counts it. A serve has to
 * land in its box, so its result decides and not the lines of the court. Any
 * other ball has the landing's own call; where that is open, a ball counted as
 * out was out, while one that was played on may have been met in the air.
 */
export function landingCall(role: ShotRole | null, practicalCall: LandingCall, counted: CountedResult | null): LandingCall {
  if (role === "serve") return counted === "in" ? "in" : counted === "fault" ? "out" : "unknown";
  return practicalCall === "unknown" && OUT.includes(counted) ? "out" : practicalCall;
}

export interface PlacementMark {
  /** Facing up: the hitter hits towards +y. */
  x: number;
  y: number;
  call: LandingCall;
  shotId: string;
  pointId: string | null;
}

export interface Placement {
  marks: PlacementMark[];
  /** Landings called in, by depth. */
  depth: Record<DepthZone, number>;
  /** Landings called in. */
  inCount: number;
  /** Landings of the player that cannot be turned to face up: the hitting side is unknown. */
  unplaced: number;
  estimated: boolean;
}

export function placement(rows: readonly ShotAnalysisRow[], playerId: string): Placement {
  const marks: PlacementMark[] = [];
  const depth: Record<DepthZone, number> = { short: 0, middle: 0, deep: 0 };
  let estimated = false;
  let unplaced = 0;
  for (const row of rows) {
    const population = practicalShotPopulation(row);
    if (population?.playerId !== playerId || row.role === "serve" || row.landing === null) continue;
    const side: SideId | null = population.side;
    if (side === null) {
      unplaced++;
      continue;
    }
    const { x, y } = facingUp(side, row.landing.x, row.landing.y);
    const call = landingCall(row.role, row.landing.practicalCall, row.practicalOutcome?.result ?? null);
    marks.push({ x, y, call, shotId: row.id, pointId: row.pointId });
    estimated ||= row.landing.source === "estimated" || row.landing.practicalSources.length > 0;
    if (call === "in") depth[depthZone(Math.abs(y))]++;
  }
  return { marks, depth, inCount: depth.short + depth.middle + depth.deep, unplaced, estimated };
}
