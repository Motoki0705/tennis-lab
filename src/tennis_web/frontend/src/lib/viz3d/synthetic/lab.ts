/**
 * Data for the development page /dev/viz, built on the server from the demo
 * match. Everything is synthetic.
 */
import type { MatchDetail } from "@/lib/contract/types";
import { demoMatches } from "@/lib/demo/generate";
import { SLOT } from "@/lib/viz3d/palette";

import { sideLabelsOf } from "../adapters";
import type { MissingCount } from "../missing";
import type { CourtSide } from "../side";
import { pointLink } from "../point-link";
import type { PoseSequence } from "../skeleton";
import type { TrajectoryItem } from "../trajectories";
import { LAB_MATCH_ID } from "./lab-ids";
import { syntheticPositions } from "./positions";
import { syntheticSwing, withBallGap, withOccludedJoints } from "./poses";
import { syntheticServes } from "./serves";
import { syntheticShotRows, toTrajectoryItems } from "./shots";

export function labMatch(): MatchDetail {
  const match = demoMatches().find((m) => m.id === LAB_MATCH_ID);
  if (!match) throw new Error(`Demo match ${LAB_MATCH_ID} is missing`);
  return match;
}

/** The API pairs mapped onto the parts' sides. */
export function sideLabels(match: MatchDetail): Record<CourtSide, string> {
  return sideLabelsOf(match.sides);
}

/** Trajectories by the hitter's pair; `unknown` holds shots whose hitter is not resolved. */
export function labTrajectories(): Record<CourtSide | "unknown", { items: TrajectoryItem[]; missing: MissingCount[] }> {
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

export type SwingSet = "same_spot" | "across_ends";

/**
 * Swings for the pose lab. `same_spot`: a success and a late miss at the same
 * place (COCO17). `across_ends`: the same two plus a success at the other end
 * and another place, as SMPL 24 joints, so the layout has to keep players far
 * apart in view.
 */
export function labSwings(set: SwingSet = "same_spot"): PoseSequence[] {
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
    skeleton: "coco17",
    contactWindow: { start: -0.033, end: 0.05 },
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
    skeleton: "coco17",
    contactWindow: { start: -0.067, end: 0.033 },
    qualityNotes: ["左ひじ・左手首: −0.20〜−0.05秒は2視点に届かず、描かない", "ボール: +0.10〜+0.20秒は追跡が途切れた"],
  });
  // The left arm is hidden behind the body for a moment and the ball track drops out, as in a real estimate.
  const pair = [success, withBallGap(withOccludedJoints(late, ["left_elbow", "left_wrist"], -0.2, -0.05), 0.1, 0.2)];
  if (set === "same_spot") return pair;
  const far = syntheticSwing({
    id: "swing-far",
    label: "B側で入ったフォア",
    side: "B",
    color: SLOT.violet,
    at: { x: -1.8, y: 10.9 },
    lateSec: 0.02,
    kneeLoad: 0.7,
    miss: false,
    point: point("demo-001-p5"),
    skeleton: "smpl24",
    contactWindow: null,
  });
  return [...pair, far];
}
