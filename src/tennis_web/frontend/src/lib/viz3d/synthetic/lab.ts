/**
 * Data for the development page /dev/viz, built on the server from the demo
 * match. Everything is synthetic.
 */
import type { MatchDetail, SideId } from "@/lib/contract/types";
import { demoMatches } from "@/lib/demo/generate";
import { SLOT } from "@/lib/viz3d/palette";

import type { MissingCount } from "../missing";
import { pointLink } from "../point-link";
import type { PoseSequence } from "../skeleton";
import type { TrajectoryItem } from "../trajectories";
import { LAB_MATCH_ID } from "./lab-ids";
import { syntheticPositions } from "./positions";
import { syntheticSwing, withOccludedJoints } from "./poses";
import { syntheticServes } from "./serves";
import { syntheticShotRows, toTrajectoryItems } from "./shots";


export function labMatch(): MatchDetail {
  const match = demoMatches().find((m) => m.id === LAB_MATCH_ID);
  if (!match) throw new Error(`Demo match ${LAB_MATCH_ID} is missing`);
  return match;
}

export function sideLabels(match: MatchDetail): Record<SideId, string> {
  return { A: match.sides[0].label, B: match.sides[1].label };
}

/** Trajectories by the hitter's pair; `unknown` holds shots whose hitter is not resolved. */
export function labTrajectories(): Record<SideId | "unknown", { items: TrajectoryItem[]; missing: MissingCount[] }> {
  const rows = syntheticShotRows(labMatch());
  return {
    A: toTrajectoryItems(rows.filter((r) => r.shot.hitter.side === "A")),
    B: toTrajectoryItems(rows.filter((r) => r.shot.hitter.side === "B")),
    unknown: toTrajectoryItems(rows.filter((r) => r.shot.hitter.side === null)),
  };
}

export function labServes() {
  const match = labMatch();
  const serves = syntheticServes(match);
  const servers = new Map(match.points.map((p) => [p.id, p.server?.side ?? null]));
  return {
    A: serves.filter((s) => servers.get(s.id.replace(/-serve\d$/, "")) === "A"),
    B: serves.filter((s) => servers.get(s.id.replace(/-serve\d$/, "")) === "B"),
  };
}

export function labPositions() {
  return syntheticPositions(labMatch());
}

export function labSwings(): PoseSequence[] {
  const match = labMatch();
  const point = (id: string) => {
    const found = match.points.find((p) => p.id === id);
    if (!found) throw new Error(`Demo point ${id} is missing`);
    return pointLink(found);
  };
  const at = { x: 2.2, y: -10.6 };
  const success = syntheticSwing({
    id: "swing-in",
    label: "入ったフォア",
    side: "A",
    color: SLOT.aqua,
    at,
    lateSec: 0,
    kneeLoad: 0.85,
    miss: false,
    point: point("demo-001-p3"),
  });
  const late = syntheticSwing({
    id: "swing-net",
    label: "ネットしたフォア（振り遅れ）",
    side: "A",
    color: SLOT.yellow,
    at,
    lateSec: 0.07,
    kneeLoad: 0.35,
    miss: true,
    point: point("demo-001-p8"),
  });
  // The left arm is hidden behind the body for a moment, as in a real estimate.
  return [success, withOccludedJoints(late, [18, 20, 22], -0.2, -0.05)];
}
