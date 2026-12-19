import {
  POSITION_OUTCOMES,
  POSITION_PHASES,
  POSITION_ZONES,
  type MatchDetail,
  type MetricCell,
  type MetricEvidence,
  type MetricValue,
  type PlayerPosition,
  type PositionCoverage,
  type PositionOutcome,
  type PositionPage,
  type PositionPhase,
  type PositionZone,
} from "./types";
import { metricSubject, playerSubject, subjectPlayer, TEAM_SUBJECTS, type MetricSubject } from "./metric-subject";

export const POSITION_PAGE_SIZE = 500;
export const POSITION_COORDINATES = "court_pair_a_negative_y";
export const POSITION_ZONE_METRIC = "position.zone_share";
export const POSITION_ZONE_VERSION = "player_position_zone.v1";
const SIDES = TEAM_SUBJECTS;

export type PositionAnalysis = Pick<PositionPage, "generation" | "positions" | "coverage" | "unavailableReason">;

export class PositionGenerationMismatch extends Error {
  name = "PositionGenerationMismatch";
}

function tally(reasons: readonly (string | null)[]): Record<string, number> {
  const counts = new Map<string, number>();
  for (const reason of reasons) {
    if (reason !== null) counts.set(reason, (counts.get(reason) ?? 0) + 1);
  }
  return Object.fromEntries(counts);
}

export function positionCoverage(rows: readonly PlayerPosition[]): PositionCoverage {
  return {
    rows: rows.length,
    withPosition: rows.filter((row) => row.position !== null).length,
    withOutcome: rows.filter((row) => row.outcome !== null).length,
    missingByReason: tally(rows.map((row) => row.missingReason)),
    outcomeMissingByReason: tally(rows.map((row) => row.outcomeMissingReason)),
    zoneMissingByReason: tally(rows.map((row) => row.zoneMissingReason)),
    unassignedByReason: tally(rows.filter((row) => row.side === null).map((row) =>
      row.winnerSide === null ? row.missingReason : row.outcomeMissingReason,
    )),
  };
}

function sameCounts(actual: Record<string, number>, expected: Record<string, number>): boolean {
  return actual !== null && typeof actual === "object" && !Array.isArray(actual)
    && Object.keys(actual).length === Object.keys(expected).length
    && Object.entries(expected).every(([reason, count]) => Object.hasOwn(actual, reason) && actual[reason] === count);
}

function sameCoverage(actual: PositionCoverage, expected: PositionCoverage): boolean {
  return actual?.rows === expected.rows
    && actual.withPosition === expected.withPosition
    && actual.withOutcome === expected.withOutcome
    && sameCounts(actual.missingByReason, expected.missingByReason)
    && sameCounts(actual.outcomeMissingByReason, expected.outcomeMissingByReason)
    && sameCounts(actual.zoneMissingByReason, expected.zoneMissingByReason)
    && sameCounts(actual.unassignedByReason, expected.unassignedByReason);
}

function nonemptyText(value: unknown): value is string {
  return typeof value === "string" && value.trim().length > 0;
}

function checkRow(row: PlayerPosition) {
  if (!nonemptyText(row.id) || !nonemptyText(row.pointId) || !POSITION_PHASES.includes(row.phase)
    || (row.playerId !== null && !nonemptyText(row.playerId)) || (row.shotId !== null && !nonemptyText(row.shotId))
    || (row.side !== null && !SIDES.includes(row.side))
    || (row.winnerSide !== null && !SIDES.includes(row.winnerSide))) {
    throw new Error(`Invalid position row ${row.id}.`);
  }
  const outcome = row.side === null || row.winnerSide === null ? null : row.side === row.winnerSide ? "won" : "lost";
  if (row.outcome !== outcome || (outcome === null ? !nonemptyText(row.outcomeMissingReason) : row.outcomeMissingReason !== null)) {
    throw new Error(`Invalid outcome or missing reason for position ${row.id}.`);
  }
  const validPosition = row.position === null
    ? nonemptyText(row.missingReason)
    : Number.isFinite(row.position?.x) && Number.isFinite(row.position?.y) && row.missingReason === null;
  const validZone = row.zone === null
    ? nonemptyText(row.zoneMissingReason)
    : POSITION_ZONES.includes(row.zone) && row.position !== null && row.zoneMissingReason === null;
  if (!validPosition || !validZone) throw new Error(`Invalid coordinates, zone or missing reason for position ${row.id}.`);
  if (!row.quality || (row.quality.observed !== null && typeof row.quality.observed !== "boolean")
    || row.input?.positionVersion !== "player_position.v1" || row.input.zoneVersion !== POSITION_ZONE_VERSION) {
    throw new Error(`Invalid quality or input version for position ${row.id}.`);
  }
}

/** Load unfiltered pages in order and check every response against the match generation. */
export async function loadPositionPages(
  expectedGeneration: MatchDetail["source"]["generation"] | undefined,
  read: (offset: number, limit: number) => PositionPage | Promise<PositionPage>,
): Promise<PositionAnalysis> {
  const first = await read(0, POSITION_PAGE_SIZE);
  const { generation, total, coverage, unavailableReason } = first;
  const expected = expectedGeneration === undefined ? generation : expectedGeneration;
  const positions: PlayerPosition[] = [];
  const ids = new Set<string>();

  function append(page: PositionPage, offset: number) {
    if (!nonemptyText(expected) || page.generation !== expected) {
      throw new PositionGenerationMismatch(`Position page at offset ${offset} differs from match generation ${expected} (received ${page.generation}).`);
    }
    if (page.coordinateSystem !== POSITION_COORDINATES || page.unavailableReason !== unavailableReason
      || ![null, "reviewed_sequence_required", "positioning_requires_extraction"].includes(unavailableReason)) {
      throw new Error(`Invalid coordinate system or availability on position page at offset ${offset}.`);
    }
    if (!Number.isSafeInteger(total) || total < 0 || page.total !== total || page.offset !== offset || page.limit !== POSITION_PAGE_SIZE
      || !Array.isArray(page.positions) || page.positions.length !== Math.min(POSITION_PAGE_SIZE, total - offset)) {
      throw new Error(`Invalid position pagination at offset ${offset}.`);
    }
    if (page.coverage?.rows !== total || !sameCoverage(page.coverage, coverage)) {
      throw new Error(`Inconsistent position coverage at offset ${offset}.`);
    }
    for (const row of page.positions) {
      checkRow(row);
      if (ids.has(row.id)) throw new Error(`Duplicate position id ${row.id}.`);
      ids.add(row.id);
      positions.push(row);
    }
  }

  append(first, 0);
  const offsets = Array.from({ length: Math.max(Math.ceil(total / POSITION_PAGE_SIZE) - 1, 0) }, (_, i) => (i + 1) * POSITION_PAGE_SIZE);
  const concurrency = 4;
  for (let start = 0; start < offsets.length; start += concurrency) {
    const batch = offsets.slice(start, start + concurrency);
    const pages = await Promise.all(batch.map((offset) => read(offset, POSITION_PAGE_SIZE)));
    pages.forEach((page, index) => append(page, batch[index]));
  }
  if (!sameCoverage(coverage, positionCoverage(positions))) {
    throw new Error("Position coverage does not match the rows.");
  }
  if ((total === 0 && unavailableReason === null) || (total > 0 && unavailableReason === "positioning_requires_extraction")) {
    throw new Error("Position availability does not match the rows.");
  }
  return { generation: first.generation, positions, coverage, unavailableReason };
}

export function positionZoneCondition(phase: PositionPhase, outcome: PositionOutcome, zone: PositionZone): string {
  return `phase=${phase}&outcome=${outcome}&zone=${zone}`;
}

export function positionZonePopulation(rows: readonly PlayerPosition[], phase: PositionPhase, subject: MetricSubject, outcome: PositionOutcome) {
  // A borrowed zone need not have drawable coordinates. Project changes only
  // for the population check, leaving positionViewData and coverage untouched.
  const slots = rows.flatMap((row) => {
    if (row.phase !== phase || row.winnerSide === null || row.zonePopulation === "outside_play") return [];
    return [row.zonePopulation ? { ...row, ...row.zonePopulation } : row];
  });
  if (subject !== "A" && subject !== "B") {
    return playerPositionPopulation(slots, subjectPlayer(subject)!, outcome);
  }
  // Each moment with a confirmed winner allocates two candidate slots per pair.
  const side = subject;
  const matchingWinner = slots.filter((row) => (row.winnerSide === side) === (outcome === "won"));
  const assigned = matchingWinner.filter((row) => row.side === side);
  const candidateCount = matchingWinner.length / 2;
  if (matchingWinner.length % 4 !== 0 || assigned.length > candidateCount) {
    throw new Error(`Invalid candidate slots for ${phase}/${side}/${outcome}.`);
  }
  const unknownByReason = tally(assigned.map((row) => row.zoneMissingReason));
  if (assigned.length < candidateCount) {
    unknownByReason.player_side_unresolved = (unknownByReason.player_side_unresolved ?? 0) + candidateCount - assigned.length;
  }
  const zones = assigned.flatMap((row) => row.zone === null ? [] : [row.zone]);
  return { candidateCount, zones, unknownByReason };
}

function playerPositionPopulation(rows: readonly PlayerPosition[], player: string, outcome: PositionOutcome) {
  const moments = new Map<string, PlayerPosition[]>();
  for (const row of rows) {
    const key = JSON.stringify([row.clipId, row.pointId, row.shotId]);
    const moment = moments.get(key) ?? [];
    moment.push(row);
    moments.set(key, moment);
  }
  const zones: PositionZone[] = [];
  const holds: (string | null)[] = [];
  for (const moment of moments.values()) {
    const winner = moment[0].winnerSide!;
    const side = outcome === "won" ? winner : winner === "A" ? "B" : "A";
    const sideHasRoom = moment.filter((row) => row.side === side).length < 2;
    const possibleSlots = moment.filter((row) => row.side === side || (row.side === null && sideHasRoom));
    const selected = moment.find((row) => row.playerId === player);
    if (selected === undefined) {
      if (possibleSlots.some((row) => row.playerId === null)) {
        holds.push("position_player_unresolved");
      }
    } else if (selected.outcome === null && possibleSlots.includes(selected)) {
      holds.push(selected.outcomeMissingReason);
    } else if (selected.outcome === outcome) {
      if (selected.zone === null) holds.push(selected.zoneMissingReason);
      else zones.push(selected.zone);
    }
  }
  return { candidateCount: zones.length + holds.length, zones, unknownByReason: tally(holds) };
}

export interface PositionZoneGroup {
  candidateCount: number;
  denominator: number;
  unknownByReason: Record<string, number>;
  shares: Record<PositionZone, { value: MetricValue } & Pick<MetricEvidence, "estimatedInputCount" | "estimatedInputBreakdown">>;
}

export interface PositionZoneSubject {
  subject: MetricSubject;
  won: PositionZoneGroup;
  lost: PositionZoneGroup;
}

/** Keep the saved rates. Use rows to ensure they describe the same population and bins. */
export function positionZoneTable(
  match: Pick<MatchDetail, "metrics" | "metricDefinitions" | "players">,
  analysis: Pick<PositionAnalysis, "positions" | "unavailableReason">,
): Record<PositionPhase, PositionZoneSubject[]> | null {
  const definitions = match.metricDefinitions.filter((d) => d.id === POSITION_ZONE_METRIC);
  const cells = match.metrics.filter((cell) => cell.metricId === POSITION_ZONE_METRIC);
  if (analysis.unavailableReason !== null && definitions.length === 0 && cells.length === 0) return null;
  const scopes = match.players.length ? ["side", "player"] : ["side"];
  const subjects = [...SIDES, ...match.players.map(({ id }) => playerSubject(id))];
  const expectedCount = POSITION_PHASES.length * subjects.length * POSITION_OUTCOMES.length * POSITION_ZONES.length;
  if (analysis.unavailableReason !== null || definitions.length !== scopes.length
    || !scopes.every((scope) => definitions.some((d) => d.scope === scope && d.unit === "ratio" && d.definitionVersion === "2"))
    || cells.length !== expectedCount) {
    throw new Error("Missing or inconsistent position zone definition or cells.");
  }
  const byKey = new Map(cells.map((cell) => [JSON.stringify([metricSubject(cell), cell.condition]), cell]));

  function group(phase: PositionPhase, subject: MetricSubject, outcome: PositionOutcome): PositionZoneGroup {
    const { candidateCount, zones, unknownByReason } = positionZonePopulation(analysis.positions, phase, subject, outcome);
    const denominator = zones.length;
    const missing = candidateCount - denominator;
    const player = subjectPlayer(subject);
    const shares = Object.fromEntries(POSITION_ZONES.map((zone) => {
      const condition = positionZoneCondition(phase, outcome, zone);
      const cell = byKey.get(JSON.stringify([subject, condition]));
      const numerator = zones.filter((z) => z === zone).length;
      const evidence = cell?.evidence;
      if (!evidence || evidence.subjectType !== (player === null ? "team" : "player")
        || evidence.subjectId !== (player ?? subject) || evidence.binVersion !== POSITION_ZONE_VERSION
        || evidence.filters?.phase !== phase || evidence.filters.outcome !== outcome || evidence.filters.zone !== zone
        || evidence.candidateCount !== candidateCount || evidence.denominator !== denominator || evidence.numerator !== numerator
        || evidence.unknownCount !== missing || !sameCounts(evidence.unknownByReason, unknownByReason) || !sameCounts(evidence.excludedByReason, {})
        || !validZoneValue(cell, numerator, denominator, missing)) {
        throw new Error(`Position zone cell ${subject}/${condition} does not match the rows or contract.`);
      }
      const { estimatedInputCount, estimatedInputBreakdown } = evidence;
      return [zone, { value: cell.value, estimatedInputCount, estimatedInputBreakdown }];
    })) as PositionZoneGroup["shares"];
    return { candidateCount, denominator, unknownByReason, shares };
  }

  return Object.fromEntries(POSITION_PHASES.map((phase) => [
    phase, subjects.map((subject) => ({ subject, won: group(phase, subject, "won"), lost: group(phase, subject, "lost") })),
  ])) as Record<PositionPhase, PositionZoneSubject[]>;
}

function validZoneValue({ value, evidence }: MetricCell, numerator: number, denominator: number, missing: number): boolean {
  if (denominator === 0) {
    return value?.kind === "unavailable" && nonemptyText(value.reason)
      && evidence?.status === "unavailable" && evidence.estimateKind === "unavailable";
  }
  return value?.kind === "reference" && value.numerator === numerator && value.denominator === denominator && value.unresolved === missing
    && Number.isFinite(value.value) && Math.abs(value.value - numerator / denominator) < 1e-12
    && evidence?.status === (missing > 0 ? "partial" : "complete") && evidence.estimateKind === "reference";
}
