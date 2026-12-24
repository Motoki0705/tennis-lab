import { metricPresentation } from "@/lib/contract/statistics-copy";
import {
  SERVE_ANALYSIS_VERSION, SERVE_COURSES, SERVE_METRIC_UNITS, SERVE_OUTCOMES, SERVE_SIDES,
  serveConditionKey, serveMetricSpecs,
} from "@/lib/contract/serve-analysis";
import { playerSubject, subjectPlayer, TEAM_SUBJECTS } from "@/lib/contract/metric-subject";
import type { MetricDefinition, Point, ServeAnalysis, ServeAnalysisRow, Shot, TrajectoryPoint } from "@/lib/contract/types";
import { COURT } from "@/lib/court/geometry";
import { simulateFlight } from "@/lib/viz3d/synthetic/flight";

import { cellOf, serveSample } from "./analytics-rules";

export const SERVE_METRIC_DEFINITIONS: MetricDefinition[] = (Object.keys(SERVE_METRIC_UNITS) as (keyof typeof SERVE_METRIC_UNITS)[])
  .flatMap((id) => (["side", "player"] as const).map((scope) => ({
    id, scope, group: "serve", unit: SERVE_METRIC_UNITS[id], higherIsBetter: null, definitionVersion: "demo.v0",
    ...metricPresentation(id),
  })));

function trajectoryOf({ contact, landing, netFault, speedKmh }: Shot): Pick<ServeAnalysisRow, "trajectory" | "trajectoryMissingReason"> {
  if (contact === null || contact.heightM === null) return { trajectory: null, trajectoryMissingReason: "contact_coordinates_missing" };
  if (speedKmh === null) return { trajectory: null, trajectoryMissingReason: "outgoing_speed_unavailable" };
  const target = netFault ? { x: contact.x * 0.6, y: 0, z: 0.55 } : landing;
  if (target === null) return { trajectory: null, trajectoryMissingReason: "demo_landing_missing" };
  const samples = simulateFlight({ from: [contact.x, contact.y, contact.heightM], to: target, speedKmh, clearNet: !netFault });
  return {
    trajectory: {
      version: "shot_trajectory.v1", coordinateSystem: "court_pair_a_negative_y", sourceKind: "estimated",
      input: { sceneSchemaVersion: 0, sceneSha256: "demo", geometryVersion: "demo.v0", observationSha256: null },
      segments: [samples.map<TrajectoryPoint>((sample) => [...sample])],
    },
    trajectoryMissingReason: null,
  };
}

/** Use the synthetic match's own attempts, geometry and point IDs. */
function serveRow(point: Point, shot: Shot, serveNumber: 1 | 2): ServeAnalysisRow {
  const serverTeam = point.server?.side ?? null;
  const playerId = point.server?.playerId ?? null;
  const pointWinnerTeam = point.winner?.status === "confirmed" ? point.winner.side : null;
  const pointOutcome = serverTeam === null || pointWinnerTeam === null ? null : serverTeam === pointWinnerTeam ? "won" : "lost";
  const score = point.scoreBefore;
  const serveSide = score === null ? null : (score.points.A + score.points.B) % 2 ? "ad" : "deuce";
  const serveSideMissingReason = serveSide === null ? "score_before_unconfirmed" : null;
  const serveType = shot.stroke === "serve_overhead" || shot.stroke === "serve_underhand" ? shot.stroke : null;
  const result = shot.netFault || shot.landing?.call === "out" ? "fault" : shot.landing?.call === "in" ? "in" : null;
  const resultMissingReason = result === null ? "serve_result_unresolved" : null;
  // The demo generates landings in the diagonal half, even when they are long.
  const third = COURT.singlesHalfWidth / 3;
  const courseMissingReason = serveSideMissingReason ?? (shot.landing?.source === "observed" ? null :
    shot.landing === null ? shot.landingMissingReason : "serve_landing_estimated");
  const across = shot.landing?.source === "observed" && serveSide !== null ? Math.abs(shot.landing.x) : null;
  const course = across === null ? null : SERVE_COURSES[across < third ? 0 : across < 2 * third ? 1 : 2];
  const landing = shot.landing;
  const practicalAcross = landing !== null && !shot.netFault && serveSide !== null && landing.practicalCall !== "unknown" && (
    result === null || (result === "in") === (landing.practicalCall === "in")
  ) ? Math.abs(landing.x) : null;
  const practicalCourse = practicalAcross === null ? null : SERVE_COURSES[practicalAcross < third ? 0 : practicalAcross < 2 * third ? 1 : 2];
  return {
    id: `sv-${shot.id}`, pointId: point.id, shotId: shot.id, serverTeam, pointWinnerTeam, pointOutcome,
    playerId, displayName: point.server?.displayName ?? null,
    playerMissingReason: playerId === null ? point.server?.playerHoldReason ?? "server_player_unknown" : null,
    pointOutcomeMissingReason: pointOutcome === null ? "human_winner_not_confirmed" : null,
    serveSide, serveSideMissingReason, serveNumber, serveNumberMissingReason: null,
    serveType, serveTypeMissingReason: serveType === null ? "serve_type_unavailable" : null,
    result, resultMissingReason,
    outcome: { result, kind: result === null ? "unavailable" : "reference", source: result === null ? null : "demo", holdReason: resultMissingReason },
    faultCause: shot.netFault ? "net_error" : result === "fault" ? "out_long" : null,
    course, courseMissingReason, practicalCourse,
    practicalCourseSources: practicalCourse !== null && landing !== null && (course === null || result === null)
      ? landing.practicalSources : [],
    speedKmh: shot.speedKmh,
    practicalPopulation: {
      serverTeam, playerId, serveSide, pointOutcome, serveType, result,
      speedKmh: shot.speedKmh, speedSources: [], resultSources: [],
      firstServe: serveNumber === 1 && playerId !== null && result !== null ? { playerId, result } : null,
    },
    speedMissingReason: shot.speedKmh === null ? "outgoing_speed_unavailable" : null,
    landing: shot.landing, landingMissingReason: shot.landingMissingReason,
    ...trajectoryOf(shot),
    evidence: {
      serveAttemptIds: [], ballEventIds: [], resultEventIds: [], pointIds: [], sequencePointIds: [],
      geometryId: null, geometryVersion: "demo.v0", courtProfileId: null, scoreSource: null, scoreBefore: score,
      projectsSha256: null, scoreLabelIds: [], attemptSource: "demo", numberBasis: "demo", numberRestriction: null,
      resultBasis: result === null ? null : "demo", outcomeGtLabelId: null, outcomeGtServeAttemptId: null,
      conflictingAttemptFields: [], attemptHoldReasons: [], scoreSide: serveSide, contactSide: serveSide,
      contactXM: shot.contact?.x ?? null, serverEnd: serverTeam === null ? null : serverTeam === "A" ? -1 : 1,
    },
  };
}

export function buildDemoServeAnalysis(matchId: string, generation: string, points: Point[], playerIds: readonly string[], source: ServeAnalysis["source"]): ServeAnalysis {
  const serves = points.flatMap((point) => point.shots.filter((shot) => shot.role === "serve").map((shot, i) => {
    if (i > 1) throw new Error(`Demo point ${point.id} has more than two serve attempts.`);
    return serveRow(point, shot, i === 0 ? 1 : 2);
  }));
  const metrics = [...TEAM_SUBJECTS, ...playerIds.map(playerSubject)].flatMap((subject) => SERVE_SIDES.flatMap((serveSide) => SERVE_OUTCOMES.flatMap((outcome) =>
    serveMetricSpecs(serveSide, outcome).map((spec) => {
      const playerId = subjectPlayer(subject);
      const side = subject === "A" || subject === "B" ? subject : null;
      const condition = serveConditionKey(spec.bins);
      const samples = serves.map((serve) => serveSample(serve, subject, spec));
      const practical = spec.id === "serve.course_share" ? serves.map((serve) => serveSample(serve, subject, spec, true)) : samples;
      return {
        metricId: spec.id, side, playerId, condition,
        ...cellOf(samples, spec.id !== "serve.mean_speed", {
          snapshotId: `demo:${matchId}:${spec.id}:${subject}:${condition}`,
          subjectType: playerId === null ? "team" : "player", subjectId: playerId ?? subject,
          filters: { bins: spec.bins }, binVersion: SERVE_ANALYSIS_VERSION, candidateCount: serves.length, winnerSource: null,
        }, practical),
      };
    }),
  )));
  return { matchId, generation, source, serves, metrics };
}
