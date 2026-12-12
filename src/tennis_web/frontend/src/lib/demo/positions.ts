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

function momentRows(rng: Rng, point: Point, sides: readonly MatchSide[], shot: Shot | null): PlayerPosition[] {
  const phase = shot === null ? "point_end" : shot.role === "serve" ? "serve_contact" : "shot_contact";
  const winnerSide = point.winner?.status === "confirmed" ? point.winner.side : null;
  const endMissing = shot === null && (point.durationSec === null || rng.chance(0.12));
  const momentTime = shot ? shot.timeSec : point.durationSec;
  const frame = endMissing || momentTime === null ? null : Math.round(momentTime * FPS);
  return sides.flatMap(({ id, players }, sideIndex) => players.map((player, i) => {
    const side = endMissing ? null : id;
    const outcome = winnerSide === null || side === null ? null : side === winnerSide ? "won" : "lost";
    const missingReason = endMissing ? "point_end_unresolved" : rng.chance(0.05) ? rng.pick(["player_not_observed", "body_position_invalid"]) : null;
    const position = missingReason === null ? demoPositionAt(rng, id, player.role === "front", phase, outcome === "lost") : null;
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
  const positions = points.flatMap((point) => [...point.shots, null].flatMap((shot) => momentRows(rng, point, sides, shot)));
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
