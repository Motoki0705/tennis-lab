/**
 * Adapters from API rows to the props of the 3D parts. The parts depend only
 * on their own prop types; these functions are the one place that knows the
 * API shape (`contract/types.ts`).
 */
import { estimateRuleLabel, holdLabel, isConflictReason, reasonLabel } from "@/lib/contract/statistics-copy";
import type { MatchDetail, PlayerPosition, Point, ServeAnalysisRow, Shot, ShotTrajectory, SideId } from "@/lib/contract/types";
import { formatValue, SERVE_COURSE_LABEL, STROKE_LABEL } from "@/lib/format";

import { countByReason, type MissingCount } from "./missing";
import { pointLink } from "./point-link";
import type { PositionQuality, PositionSample } from "./positions";
import type { ServeItem } from "./serves";
import type { CourtSide } from "./side";
import type { BounceMark, TrajectorySample } from "./trajectories";

export const TRAJECTORY_SOURCE_LABEL: Record<ShotTrajectory["sourceKind"], string> = {
  observed: "観測",
  estimated: "推定",
};

/** The pieces of a `shot_trajectory.v1`. Refuses any other version or frame instead of guessing. */
export function trajectorySegments(trajectory: ShotTrajectory): TrajectorySample[][] {
  if (trajectory.version !== "shot_trajectory.v1") {
    throw new Error(`Unsupported trajectory version ${JSON.stringify(trajectory.version)}`);
  }
  if (trajectory.coordinateSystem !== "court_pair_a_negative_y") {
    throw new Error(`Unsupported coordinate system ${JSON.stringify(trajectory.coordinateSystem)}`);
  }
  return trajectory.segments;
}

/** The bounce mark from a shot row's `landing` (#3590 uses the same field for the bounce). */
export function bounceFromLanding(landing: Shot["landing"]): BounceMark | null {
  return landing ? { x: landing.x, y: landing.y, call: landing.call, source: landing.source } : null;
}

const SERVE_RESULT_LABEL = { in: "イン", fault: "フォルト", let: "レット" } as const;

/** The list and the selected trajectory share this label. Only mark the disputed field. */
function serveHold(row: ServeAnalysisRow, field: "serve_number" | "result"): string {
  const number = field === "serve_number";
  const reason = number ? row.serveNumberMissingReason : row.resultMissingReason;
  // A hold on the whole attempt can take precedence over a field-specific conflict.
  const conflict = row.evidence.conflictingAttemptFields.includes(field) ? "outcome_gt_serve_conflict" : reason;
  if (conflict && isConflictReason(conflict)) {
    return `サーブ${number ? "番号" : "結果"}に矛盾（${reasonLabel(conflict)}）`;
  }
  return number ? "番号不明のサーブ" : "結果不明";
}

/** A drawable attempt and the facts used to find it from the match's statistics. */
export type ServeAnalysisItem = ServeItem & Pick<
  ServeAnalysisRow, "result" | "practicalCourse" | "serveType" | "speedKmh" | "playerId"
> & { numberEstimate: string | null };

/** Keep every attempt linkable, even if the backend could not provide a trajectory. */
export function serveItem(row: ServeAnalysisRow, point: Point | null): ServeAnalysisItem {
  if ((point?.id ?? null) !== row.pointId) throw new Error(`Mismatched point for serve ${row.id}.`);
  const population = row.practicalPopulation === undefined ? row : row.practicalPopulation;
  const basis = row.evidence.numberBasis;
  const numberEstimate = row.serveNumber === 2 && basis === "second_serve_after_fault" ? estimateRuleLabel(basis) : null;
  const number = row.serveNumber === null ? serveHold(row, "serve_number") : `第${row.serveNumber}サーブ${numberEstimate ? "（推定）" : ""}`;
  const result = row.result === null ? serveHold(row, "result") : SERVE_RESULT_LABEL[row.result];
  const reference = row.outcome.kind === "reference" ? "（参考）" : "";
  const withReason = (value: string | null, reason: string | null) => value ?? (reason === null ? "不明" : holdLabel(reason));
  return {
    id: row.id,
    playerId: population?.playerId ?? null,
    serveSide: population?.serveSide ?? null,
    outcome: population?.pointOutcome ?? null,
    serveNumber: row.serveNumber,
    numberEstimate,
    result: population?.result ?? null,
    practicalCourse: row.practicalCourse,
    serveType: population?.serveType ?? null,
    speedKmh: population?.speedKmh ?? null,
    segments: row.trajectory === null ? [] : trajectorySegments(row.trajectory),
    trajectoryMissingReason: row.trajectoryMissingReason === null ? null : holdLabel(row.trajectoryMissingReason),
    bounce: bounceFromLanding(row.landing),
    point: point && pointLink(point),
    label: `${point ? `ポイント ${point.index} · ` : ""}${number} · ${result}${reference}${row.displayName ? ` · ${row.displayName}` : ""}`,
    details: [
      ...(numberEstimate ? [{ label: "番号の推定根拠", value: numberEstimate }] : []),
      ...(row.playerMissingReason ? [{ label: "選手の保留", value: holdLabel(row.playerMissingReason) }] : []),
      { label: "打ち方", value: withReason(row.serveType && STROKE_LABEL[row.serveType], row.serveTypeMissingReason) },
      { label: "着地コース", value: withReason(row.practicalCourse && SERVE_COURSE_LABEL[row.practicalCourse], row.courseMissingReason) },
      { label: "球速", value: withReason(row.speedKmh === null ? null : `${formatValue(row.speedKmh, "kmh")} km/h`, row.speedMissingReason) },
      ...(row.trajectory ? [{ label: "軌道", value: TRAJECTORY_SOURCE_LABEL[row.trajectory.sourceKind] }] : []),
      ...(row.serveSideMissingReason ? [{ label: "サイドの保留", value: holdLabel(row.serveSideMissingReason) }] : []),
      ...(row.pointOutcomeMissingReason ? [{ label: "勝敗の保留", value: holdLabel(row.pointOutcomeMissingReason) }] : []),
    ],
  };
}

/** Both serve screens use the same rows and point links, including unassigned attempts. */
export function serveItemsByTeam(rows: readonly ServeAnalysisRow[], points: readonly Point[]) {
  const pointById = new Map(points.map((point) => [point.id, point]));
  const teams: Record<SideId | "unknown", ServeAnalysisItem[]> = { A: [], B: [], unknown: [] };
  for (const row of rows) {
    const point = row.pointId === null ? null : pointById.get(row.pointId) ?? null;
    const population = row.practicalPopulation === undefined ? row : row.practicalPopulation;
    teams[population?.serverTeam ?? "unknown"].push(serveItem(row, point));
  }
  return teams;
}

/** The parts' side for an API pair id (pair A is the end at y < 0 in both). */
export function courtSide(side: SideId): CourtSide {
  switch (side) {
    case "A":
      return "A";
    case "B":
      return "B";
  }
}

/** Pair labels keyed by the parts' sides. Throws unless the match has exactly pairs A and B. */
export function sideLabelsOf(sides: readonly { id: SideId; label: string }[]): Record<CourtSide, string> {
  const a = sides.filter((s) => s.id === "A");
  const b = sides.filter((s) => s.id === "B");
  if (sides.length !== 2 || a.length !== 1 || b.length !== 1) {
    throw new Error(`Expected pairs A and B, got ${JSON.stringify(sides.map((s) => s.id))}`);
  }
  return { [courtSide(a[0].id)]: a[0].label, [courtSide(b[0].id)]: b[0].label } as Record<CourtSide, string>;
}

/** A position row's `quality.observed` (#3611): `null` means the row does not say, a state of its own. */
export function positionQuality(observed: boolean | null): PositionQuality {
  if (observed === null) return "unknown";
  return observed ? "observed" : "estimated";
}

export interface PositionViewData {
  samples: PositionSample[];
  missing: MissingCount[];
  outcomeMissing: MissingCount[];
}

/** Adapt one phase. Missing coordinates and pair assignments have no mark. */
export function positionViewData(
  rows: readonly PlayerPosition[],
  match: Pick<MatchDetail, "points">,
): PositionViewData {
  const points = new Map(match.points.map((point) => [point.id, point]));
  const samples: PositionSample[] = [];
  const missing: string[] = [];
  const outcomeMissing: string[] = [];
  for (const row of rows) {
    if (row.outcomeMissingReason !== null) outcomeMissing.push(holdLabel(row.outcomeMissingReason));
    if (row.position === null || row.side === null) {
      missing.push(holdLabel(row.missingReason ?? row.outcomeMissingReason ?? "pair_side_unresolved"));
      continue;
    }
    const point = points.get(row.pointId);
    if (!point) throw new Error(`Position ${row.id} refers to a point outside the match: ${row.pointId}.`);
    const shot = row.shotId === null ? undefined : point.shots.find((candidate) => candidate.id === row.shotId);
    const name = row.displayName ?? "選手不明";
    samples.push({
      id: row.id,
      side: courtSide(row.side),
      playerId: row.playerId,
      x: row.position.x,
      y: row.position.y,
      quality: positionQuality(row.quality.observed),
      group: row.outcome ?? "unresolved",
      label: `第${point.index}ポイント ${shot ? `第${shot.index}打 ` : ""}${name}`,
      point: pointLink(point),
    });
  }
  return { samples, missing: countByReason(missing), outcomeMissing: countByReason(outcomeMissing) };
}
