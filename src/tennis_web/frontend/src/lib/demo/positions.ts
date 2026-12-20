import { metricPresentation } from "@/lib/contract/statistics-copy";
import {
  POSITION_COORDINATES,
  POSITION_ZONE_METRIC,
  POSITION_ZONE_VERSION,
  positionCoverage,
  positionZoneCondition,
  positionZonePopulation,
} from "@/lib/contract/position-analysis";
import { playerSubject, subjectPlayer, TEAM_SUBJECTS } from "@/lib/contract/metric-subject";
import {
  POSITION_OUTCOMES,
  POSITION_PHASES,
  POSITION_ZONES,
  type MatchSide,
  type MetricCell,
  type MetricDefinition,
  type PlayerPosition,
  type Point,
  type PositionPage,
  type PositionPhase,
  type Shot,
  type SideId,
} from "@/lib/contract/types";
import { COURT } from "@/lib/court/geometry";

import { cellOf, unknownSample } from "./analytics-rules";
import { createRng, type Rng } from "./random";

export const DEMO_POSITION_DEFINITION: MetricDefinition = {
  id: POSITION_ZONE_METRIC,
  scope: "side",
  ...metricPresentation(POSITION_ZONE_METRIC),
  group: "rally",
  unit: "ratio",
  higherIsBetter: null,
  definitionVersion: "2",
};

const FPS = 30;
const SYNTHETIC_DIGEST = "0".repeat(64);
const INPUT: PlayerPosition["input"] = {
  manifestSha256: SYNTHETIC_DIGEST,
  sceneSchemaVersion: 5,
  sceneSha256: SYNTHETIC_DIGEST,
  sceneIndexSha256: SYNTHETIC_DIGEST,
  positionVersion: "player_position.v1",
  zoneVersion: POSITION_ZONE_VERSION,
};

export function demoPositionAt(rng: Rng, side: SideId, front: boolean, phase: PositionPhase, lost: boolean) {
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

/** How a pair stands during one point of the demo. */
type PairStyle = "staggered" | "both_back" | "both_front";
const PAIR_STYLES = [["staggered", 0.64], ["both_back", 0.2], ["both_front", 0.16]] as const;

type Spot = { x: number; y: number };
const round = ({ x, y }: Spot): Spot => ({ x: Number(x.toFixed(2)), y: Number(y.toFixed(2)) });
const frontY = (rng: Rng, end: number) => end * rng.range(1.8, 5.6);
const backY = (rng: Rng, end: number) => end * rng.range(9.4, 13.2);
const sign = (x: number) => (x < 0 ? -1 : 1);

/**
 * The four players when a rally shot is hit. The hitter stands at the shot's
 * contact; the partner and the opponents stand as their pair's style for the
 * point says. The opponents' front player leans to the straight side on a
 * miss, and the ball tends to go away from that player, so the demo has
 * arrangements with more misses and arrangements with a favoured course.
 */
function shotArrangement(rng: Rng, shot: Shot, sides: readonly MatchSide[], styles: Record<SideId, PairStyle>): Map<string, Spot> {
  const spots = new Map<string, Spot>();
  const hitterSide = shot.hitter.side;
  const hitterId = shot.hitter.playerId;
  const hitterSpot = shot.contact === null ? null : { x: shot.contact.x, y: shot.contact.y };
  // In the hitter's view, straight is the side the hitter stands on.
  const straight = sign(hitterSpot?.x ?? 0);
  const miss = shot.netFault === true || shot.landing?.call === "out";
  const landingLane = shot.landing === null ? 0 : straight * shot.landing.x;
  for (const { id, players } of sides) {
    const end = id === "A" ? -1 : 1;
    const [first, second] = players;
    const style = styles[id];
    if (id === hitterSide && hitterId !== null && hitterSpot !== null && players.some((player) => player.id === hitterId)) {
      const partner = players.find((player) => player.id !== hitterId)!;
      const partnerFront = style === "staggered" ? Math.abs(hitterSpot.y) >= COURT.serviceLineFromNet : style === "both_front";
      spots.set(hitterId, hitterSpot);
      spots.set(partner.id, round({ x: -sign(hitterSpot.x) * rng.range(0.4, 3.4), y: partnerFront ? frontY(rng, end) : backY(rng, end) }));
      continue;
    }
    if (style !== "staggered") {
      const near = style === "both_front" ? frontY : backY;
      const reach = style === "both_front" ? 3.4 : 3.8;
      spots.set(first.id, round({ x: rng.range(0.6, reach), y: near(rng, end) }));
      spots.set(second.id, round({ x: -rng.range(0.6, reach), y: near(rng, end) }));
      continue;
    }
    const lane = () => straight * rng.range(1.9, 3.6);
    const frontX = id === hitterSide ? rng.range(-3.6, 3.6)
      : miss && rng.chance(0.5) ? lane()
      : !miss && landingLane < -COURT.doublesHalfWidth / 3 && rng.chance(0.5) ? lane()
      : !miss && landingLane > COURT.doublesHalfWidth / 3 && rng.chance(0.5) ? -lane()
      : rng.range(-3.6, 3.6);
    const front = first.role === "back" ? second : first;
    const back = front === first ? second : first;
    spots.set(front.id, round({ x: frontX, y: frontY(rng, end) }));
    spots.set(back.id, round({ x: -sign(frontX) * rng.range(0.5, 3.8), y: backY(rng, end) }));
  }
  return spots;
}

function momentRows(rng: Rng, point: Point, sides: readonly MatchSide[], shot: Shot | null, styles: Record<SideId, PairStyle>): PlayerPosition[] {
  const phase = shot === null ? "point_end" : shot.role === "serve" ? "serve_contact" : "shot_contact";
  const arranged = shot !== null && phase === "shot_contact" ? shotArrangement(rng, shot, sides, styles) : null;
  const winnerSide = point.winner?.status === "confirmed" ? point.winner.side : null;
  const endMissing = shot === null && (point.durationSec === null || rng.chance(0.12));
  const momentTime = shot ? shot.timeSec : point.durationSec;
  const frame = endMissing || momentTime === null ? null : Math.round(momentTime * FPS);
  return sides.flatMap(({ id, players }, sideIndex) => players.map((player, i) => {
    const side = endMissing ? null : id;
    const outcome = winnerSide === null || side === null ? null : side === winnerSide ? "won" : "lost";
    const missingReason = endMissing ? "point_end_unresolved" : rng.chance(0.05) ? rng.pick(["player_not_observed", "body_position_invalid"]) : null;
    const position = missingReason !== null ? null
      : arranged !== null ? arranged.get(player.id)!
      : demoPositionAt(rng, id, player.role === "front", phase, outcome === "lost");
    const zoneMissingReason = missingReason ?? (rng.chance(0.04) ? "timing_window_crosses_zone" : null);
    const depth = position === null ? null : Math.abs(position.y);
    const zone = depth === null || zoneMissingReason !== null ? null
      : depth < COURT.serviceLineFromNet ? "net_to_service_line"
      : depth < COURT.halfLength ? "service_line_to_baseline" : "behind_baseline";
    const slot = sideIndex * 2 + i;
    return {
      id: `${shot?.id ?? `${point.id}-end`}-pos${slot}`,
      phase,
      pointId: point.id,
      shotId: shot?.id ?? null,
      clipId: shot?.clipId ?? point.media.clipId ?? point.id,
      frame,
      timeSec: frame === null ? null : frame / FPS,
      slot,
      localTrackId: slot,
      playerId: side === null ? null : player.id,
      displayName: side === null ? null : player.displayName,
      side,
      winnerSide,
      outcome,
      outcomeMissingReason: winnerSide === null ? "confirmed_winner_unavailable" : side === null ? missingReason : null,
      position,
      missingReason,
      zone,
      zoneMissingReason,
      quality: {
        observed: position === null ? (frame === null ? null : missingReason !== "player_not_observed") : rng.pick([true, true, true, false, null]),
        positionValid: frame === null ? null : position !== null,
        rejectionCode: null,
        frameUncertainty: frame === null ? null : 1,
        timingSpreadM: null,
        timingSpreadMissingReason: "demo_timing_spread_unavailable",
      },
      input: INPUT,
      inputSha256: SYNTHETIC_DIGEST,
      evidence: {
        sourceEventId: shot?.id ?? null,
        eventStatus: null,
        identity: null,
        pair: null,
        pairKey: side,
        teamAssignmentIds: [],
        sourceCourtEndOfA: frame === null ? null : -1,
        winnerSource: null,
        projectsSha256: null,
        outcomeLabelId: null,
        sequencePointId: null,
      },
    };
  }));
}

function positionCells(positions: PlayerPosition[], generation: string, playerIds: readonly string[]): MetricCell[] {
  const subjects = [...TEAM_SUBJECTS, ...playerIds.map(playerSubject)];
  return POSITION_PHASES.flatMap((phase) => subjects.flatMap((subject) => POSITION_OUTCOMES.flatMap((outcome) => {
    const { candidateCount, zones, unknownByReason } = positionZonePopulation(positions, phase, subject, outcome);
    const playerId = subjectPlayer(subject);
    const unknown = Object.entries(unknownByReason).flatMap(([reason, count]) => Array.from({ length: count }, () => unknownSample(reason)));
    return POSITION_ZONES.map((zone) => {
      const condition = positionZoneCondition(phase, outcome, zone);
      const resolved = zones.map((resolvedZone) => ({ kind: "counted" as const, hit: zone === resolvedZone, measurement: null, reference: true }));
      const samples = [...resolved, ...unknown];
      return {
        side: subject === "A" || subject === "B" ? subject : null,
        playerId,
        condition,
        metricId: POSITION_ZONE_METRIC,
        ...cellOf(samples, true, {
          snapshotId: `${generation}:${subject}:${condition}`,
          subjectType: playerId === null ? "team" : "player",
          subjectId: playerId ?? subject,
          filters: { phase, outcome, zone },
          binVersion: POSITION_ZONE_VERSION,
          candidateCount,
          winnerSource: null,
        }, samples),
      };
    });
  })));
}

export function buildDemoPositionAnalysis(seed: number, generation: string, points: readonly Point[], sides: readonly MatchSide[], source: PositionPage["source"]) {
  const rng = createRng(seed + 3611);
  const positions = points.flatMap((point) => {
    const styles = { A: rng.weighted(PAIR_STYLES), B: rng.weighted(PAIR_STYLES) };
    return [...point.shots, null].flatMap((shot) => momentRows(rng, point, sides, shot, styles));
  });
  const data: Omit<PositionPage, "offset" | "limit"> = {
    generation, source,
    coordinateSystem: POSITION_COORDINATES,
    unavailableReason: positions.length === 0 ? "positioning_requires_extraction" : null,
    positions,
    coverage: positionCoverage(positions),
    total: positions.length,
  };
  return { data, cells: positionCells(positions, generation, sides.flatMap(({ players }) => players.map(({ id }) => id))) };
}
