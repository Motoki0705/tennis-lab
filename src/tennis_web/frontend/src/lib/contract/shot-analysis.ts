/**
 * Stroke and contact-zone analysis contract (#3590): the five stroke types,
 * the contact zones of `contact_zone.v1`, the `shot.*` metric IDs and their
 * condition keys. The screens look cells up here and never compute a rate.
 */
import { COURT } from "@/lib/court/geometry";
import { matchesSubject, metricSubject, playerSubject, subjectPlayer, TEAM_SUBJECTS, type MetricSubject } from "./metric-subject";
import type {
  AnalysisStroke,
  ContactZone,
  MatchDetail,
  MetricEvidence,
  MetricUnit,
  MetricValue,
  PracticalMetricEvidence,
  PracticalSource,
  ShotAnalysisMetricId,
  ShotAnalysisOutcome,
  ShotAnalysisRow,
  ShotCondition,
  ShotPage,
} from "./types";

export const ANALYSIS_STROKES: readonly AnalysisStroke[] = ["forehand", "backhand", "volley_forehand", "volley_backhand", "smash"];

/** Ordered from the net to behind the baseline. */
export const CONTACT_ZONES: readonly ContactZone[] = ["net_front", "service_line", "midcourt", "baseline", "behind_baseline"];

export const CONTACT_ZONE_VERSION = "contact_zone.v2" as const;

/**
 * Lower and upper distance from the net (|y|, metres) of each zone in
 * `contact_zone.v1`. Each zone includes its lower bound. The service line and
 * baseline zones reach 1 m to either side of their line.
 */
export const ZONE_RANGE: Record<ContactZone, { from: number; to: number }> = {
  net_front: { from: 0, to: COURT.serviceLineFromNet - 1 },
  service_line: { from: COURT.serviceLineFromNet - 1, to: COURT.serviceLineFromNet + 1 },
  midcourt: { from: COURT.serviceLineFromNet + 1, to: COURT.halfLength - 1 },
  baseline: { from: COURT.halfLength - 1, to: COURT.halfLength + 1 },
  behind_baseline: { from: COURT.halfLength + 1, to: Number.POSITIVE_INFINITY },
};

export const ZONE_LABEL: Record<ContactZone, string> = {
  net_front: "ネット前",
  service_line: "サービスライン付近",
  midcourt: "中間",
  baseline: "ベースライン付近",
  behind_baseline: "ベースラインの後ろ",
};

type ShotResult = NonNullable<ShotAnalysisOutcome["result"]>;

/** Subtypes with individual rate cells, in display order. */
export const SHOT_ERRORS = ["net_error", "out_long", "out_wide", "out_both"] as const satisfies readonly ShotResult[];
export type ShotError = (typeof SHOT_ERRORS)[number];
export type ShotMiss = Exclude<ShotResult, "legal">;
export const SHOT_MISSES = [...SHOT_ERRORS, "other"] as const satisfies readonly ShotMiss[];

const ERROR_METRIC: Record<ShotError, ShotAnalysisMetricId> = {
  net_error: "shot.net_error_rate",
  out_long: "shot.out_long_rate",
  out_wide: "shot.out_wide_rate",
  out_both: "shot.out_both_rate",
};

export const SHOT_METRIC_UNITS: Record<ShotAnalysisMetricId, MetricUnit> = {
  "shot.miss_rate": "ratio",
  "shot.net_error_rate": "ratio",
  "shot.out_long_rate": "ratio",
  "shot.out_wide_rate": "ratio",
  "shot.out_both_rate": "ratio",
  "shot.mean_speed": "kmh",
  "shot.mean_contact_height": "m",
};

function isShotMetric(id: string): id is ShotAnalysisMetricId {
  return id in SHOT_METRIC_UNITS;
}

/** A stroke, a zone or both, before it becomes a condition key. */
export type ShotConditionParts = { stroke?: AnalysisStroke; zone?: ContactZone };

/** Stable condition key of a `shot.*` cell: stroke first, then zone. */
export function shotConditionKey({ stroke, zone }: ShotConditionParts): ShotCondition {
  if (stroke && zone) return `stroke=${stroke}&zone=${zone}`;
  if (stroke) return `stroke=${stroke}`;
  if (zone) return `zone=${zone}`;
  throw new Error("A shot condition needs a stroke, a zone or both.");
}

/** Every condition the contract fills: each stroke, each zone, and each pair. */
export function shotConditions(): ShotConditionParts[] {
  return [
    ...ANALYSIS_STROKES.map((stroke) => ({ stroke })),
    ...CONTACT_ZONES.map((zone) => ({ zone })),
    ...ANALYSIS_STROKES.flatMap((stroke) => CONTACT_ZONES.map((zone) => ({ stroke, zone }))),
  ];
}

/**
 * A `shot.*` cell holds a display estimate and its strict evidence.
 */
export interface ShotCell {
  value: MetricValue;
  evidence: MetricEvidence & { practical: PracticalMetricEvidence };
}

/** The metric cells of one side under one condition. */
export interface ShotCellSet {
  miss: ShotCell;
  errors: Record<ShotError, ShotCell>;
  speed: ShotCell;
  height: ShotCell;
}

/** `shot.*` cells by side and condition key. */
export type ShotMetricTable = Record<MetricSubject, Record<ShotCondition, ShotCellSet>>;

/** Shots the evidence leaves out because only one of their outcomes could be confirmed. */
export function dependentExclusions(evidence: MetricEvidence): number {
  return Object.entries(evidence.excludedByReason).reduce((sum, [reason, n]) => sum + (OUTCOME_DEPENDENT_EXCLUSIONS.has(reason) ? n : 0), 0);
}

function near(a: number, b: number): boolean {
  return Math.abs(a - b) <= 1e-12 * Math.max(1, Math.abs(b));
}

/**
 * Rejects a cell whose value is not the one its evidence stands for. The value
 * holds the unknown and the outcome-dependent shots as unresolved; a rate with
 * outcome-dependent shots is a range over them, even when nothing was counted;
 * only a count with nothing unresolved is confirmed. A rate's value, or its
 * range, must follow from the evidence's numerator and denominator.
 */
function checkCell(id: string, rate: boolean, cell: ShotCell): void {
  const { evidence, value: display } = cell;
  const { strictValue: value, practical } = evidence;
  const { numerator: n, denominator: d } = evidence;
  const k = dependentExclusions(evidence);
  const unresolved = evidence.unknownCount + k;
  const ranged = rate && k > 0;
  const agrees = (() => {
    switch (value.kind) {
      case "unavailable":
        return d === 0 && !ranged;
      case "confirmed":
        return unresolved === 0 && (value.denominator ?? d) === d && (value.numerator ?? n) === n && (!rate || near(value.value, n / d));
      case "reference":
        return !ranged && d > 0 && value.denominator === d && (value.numerator ?? n) === n && value.unresolved === unresolved && (!rate || near(value.value, n / d));
      case "interval":
        return ranged && value.denominator === d && value.unresolved === unresolved && near(value.low, n / (d + k)) && near(value.high, (n + k) / (d + k));
    }
  })();
  if (!agrees) throw new Error(`Shot analysis cell ${id} has a value that its evidence does not support.`);
  const { numerator, denominator, unknownCount, measurementSum } = practical;
  if (
    denominator === 0 ? display.kind !== "unavailable" || practical.value !== null
      : display.kind === "unavailable"
        || display.denominator !== denominator
        || display.numerator !== numerator
        || display.value !== practical.value
        || !near(display.value, (rate ? numerator : measurementSum ?? NaN) / denominator)
        || (display.kind === "reference" && display.unresolved !== unknownCount)
        || (display.kind === "confirmed" && (practical.estimatedCount > 0 || unknownCount > 0))
  ) {
    throw new Error(`Shot analysis cell ${id} disagrees with its practical estimate.`);
  }
}

/**
 * Collects the `shot.*` cells of a match. Returns null when the generation has
 * no shot analysis at all, and throws when it has some but not every cell the
 * contract promises, so a gap never shows up as an empty chart.
 */
export function shotMetricTable({ metricDefinitions, metrics, players }: Pick<MatchDetail, "metricDefinitions" | "metrics" | "players">): ShotMetricTable | null {
  const ids = Object.keys(SHOT_METRIC_UNITS) as ShotAnalysisMetricId[];
  const defined = metricDefinitions.filter((d) => isShotMetric(d.id));
  if (defined.length === 0) return null;
  const scopes = players.length ? (["side", "player"] as const) : (["side"] as const);
  for (const scope of scopes) {
    for (const id of ids) {
      const definition = defined.find((d) => d.id === id && d.scope === scope);
      if (!definition) throw new Error(`Shot analysis is missing the definition ${id} for ${scope}.`);
      if (definition.unit !== SHOT_METRIC_UNITS[id]) throw new Error(`Invalid shot analysis unit for ${id}.`);
    }
  }

  const subjects = [...TEAM_SUBJECTS, ...players.map(({ id }) => playerSubject(id))];
  const known = new Set<string>(shotConditions().map(shotConditionKey));
  const cells = new Map<string, ShotCell>();
  for (const cell of metrics) {
    if (!isShotMetric(cell.metricId)) continue;
    const subject = metricSubject(cell);
    if (subject === null || !subjects.includes(subject) || cell.condition === null || !known.has(cell.condition)) {
      throw new Error(`Unexpected shot analysis cell ${cell.metricId} side=${cell.side} condition=${cell.condition}.`);
    }
    const key = JSON.stringify([cell.metricId, subject, cell.condition]);
    if (cells.has(key)) throw new Error(`Duplicate shot analysis cell ${key}.`);
    const evidence = cell.evidence;
    if (evidence?.practical == null) throw new Error(`Shot analysis cell ${key} has no practical evidence.`);
    const player = subjectPlayer(subject);
    if (evidence.subjectType !== (player === null ? "team" : "player") || evidence.subjectId !== (player ?? subject)) {
      throw new Error(`Shot analysis cell ${key} has evidence for a different subject.`);
    }
    const shotCell = { value: cell.value, evidence: { ...evidence, practical: evidence.practical } };
    checkCell(key, SHOT_METRIC_UNITS[cell.metricId] === "ratio", shotCell);
    cells.set(key, shotCell);
  }
  const get = (metricId: ShotAnalysisMetricId, subject: MetricSubject, condition: ShotCondition): ShotCell => {
    const cell = cells.get(JSON.stringify([metricId, subject, condition]));
    if (!cell) throw new Error(`Shot analysis cell ${metricId} subject=${subject} condition=${condition} is missing.`);
    return cell;
  };

  const table = {} as ShotMetricTable;
  for (const subject of subjects) {
    table[subject] = {} as ShotMetricTable[MetricSubject];
    for (const condition of shotConditions().map(shotConditionKey)) {
      table[subject][condition] = {
        miss: get("shot.miss_rate", subject, condition),
        errors: Object.fromEntries(SHOT_ERRORS.map((e) => [e, get(ERROR_METRIC[e], subject, condition)])) as Record<ShotError, ShotCell>,
        speed: get("shot.mean_speed", subject, condition),
        height: get("shot.mean_contact_height", subject, condition),
      };
    }
  }
  return table;
}

/** All rows of a match's shot analysis, gathered from every page. */
export interface ShotAnalysis {
  generation: string;
  zoneVersion: ShotPage["zoneVersion"];
  coverage: ShotPage["coverage"];
  shots: ShotAnalysisRow[];
}

/**
 * Checks that the API's match-wide coverage counts the rows. Both come from
 * the contacts the analysis keeps (no analysis exclusion), so the analysed
 * shots, the five strokes, the centre volleys, the zones and the missing zones
 * by reason are the rows' own counts. The unknown strokes also count shots
 * left out of the analysis under their exclusion, so only their
 * `shot_subtype_unknown` part is the rows'.
 */
export function checkCoverage(coverage: ShotPage["coverage"], rows: ShotAnalysisRow[]): void {
  const strict = rows.filter((row) => row.strictCandidate !== false);
  if (rows.some((row) => row.strictCandidate === false && row.practicalPopulation == null)) {
    throw new Error("A practical-only shot needs a practical population.");
  }
  const same = (what: string, api: number, fromRows: number) => {
    if (api !== fromRows) throw new Error(`The shot coverage counts ${api} ${what}, the rows ${fromRows}.`);
  };
  const count = (test: (r: ShotAnalysisRow) => boolean) => strict.filter(test).length;
  same("analysed shots", coverage.analyzedShots, strict.length);
  for (const stroke of ANALYSIS_STROKES) same(`${stroke} shots`, coverage.byStroke[stroke], count((r) => r.stroke === stroke));
  same("centre volleys", coverage.volleyCenter, count((r) => r.stroke === "volley_center"));
  same("shots of an unknown stroke", coverage.unknownStrokeByReason.shot_subtype_unknown ?? 0, count((r) => r.stroke === null));
  same("unknown strokes in all", coverage.unknownStroke, Object.values(coverage.unknownStrokeByReason).reduce((a, b) => a + b, 0));
  for (const zone of CONTACT_ZONES) same(`shots in ${zone}`, coverage.byZone[zone], count((r) => r.zone === zone));
  const missing = new Set([...Object.keys(coverage.zoneMissingByReason), ...strict.flatMap((r) => (r.zoneMissingReason ? [r.zoneMissingReason] : []))]);
  for (const reason of missing) {
    same(`shots without a zone for ${reason}`, coverage.zoneMissingByReason[reason] ?? 0, count((r) => r.zone === null && r.zoneMissingReason === reason));
  }
}

/** Joins the pages of `/shots` and rejects pages that disagree with each other or with their coverage. */
export function joinShotPages(pages: ShotPage[]): ShotAnalysis {
  const [first] = pages;
  if (!first) throw new Error("Shot analysis needs at least one page.");
  const shots: ShotAnalysisRow[] = [];
  for (const page of pages) {
    if (page.zoneVersion !== CONTACT_ZONE_VERSION && page.zoneVersion !== "contact_zone.v1") {
      throw new Error(`Unsupported contact zone version ${page.zoneVersion}.`);
    }
    if (page.generation !== first.generation || page.zoneVersion !== first.zoneVersion
        || page.total !== first.total || JSON.stringify(page.coverage) !== JSON.stringify(first.coverage)) {
      throw new Error("Shot pages changed while they were read; reload the match.");
    }
    if (page.offset !== shots.length) throw new Error(`Shot page offset ${page.offset} does not follow ${shots.length} rows.`);
    page.shots.forEach(checkOutcome);
    shots.push(...page.shots);
  }
  if (shots.length !== first.total) throw new Error(`Read ${shots.length} shots of ${first.total}.`);
  if (new Set(shots.map((s) => s.id)).size !== shots.length) throw new Error("Shot pages repeat a shot.");
  checkCoverage(first.coverage, shots);
  return { generation: first.generation, zoneVersion: first.zoneVersion, coverage: first.coverage, shots };
}

/**
 * Hold reason of a result whose only evidence can confirm one outcome (a rally
 * that went on proves the ball was in, a net stop proves only a net error).
 * The miss rates count such shots as unresolved.
 */
export const OUTCOME_DEPENDENT_CONFIRMATION = "outcome_dependent_confirmation";

/**
 * Exclusion reasons of shots that could only confirm one outcome. A rate
 * holds them as unresolved and becomes a range over them.
 */
export const OUTCOME_DEPENDENT_EXCLUSIONS: ReadonlySet<string> = new Set([
  OUTCOME_DEPENDENT_CONFIRMATION,
  "serve_number_depends_on_own_result",
  "geometry_landing_outcome_dependent_missing",
]);

/**
 * True when the rates leave the shot out because its own result decides
 * whether it could be confirmed, and run their range over it: a result only
 * one outcome could confirm, or a landing that was not observed.
 */
export function isRangedOutcome({ holdReason }: ShotAnalysisOutcome): boolean {
  return holdReason !== null && OUTCOME_DEPENDENT_EXCLUSIONS.has(holdReason);
}

/** How a shot's outcome counts in `shot.miss_rate`, by the analytics' own rule. */
export type ShotOutcomeGroup = "miss" | "legal" | "unresolved";

export function shotOutcomeGroup({ result, holdReason }: ShotAnalysisOutcome): ShotOutcomeGroup {
  if (result === null || holdReason !== null) return "unresolved";
  return result === "legal" ? "legal" : "miss";
}

export function practicalOutcomeGroup(outcome: ShotAnalysisRow["practicalOutcome"]): ShotOutcomeGroup {
  if (outcome === null) return "unresolved";
  return outcome.result === "legal" ? "legal" : "miss";
}

/**
 * Rejects an outcome that breaks the contract: a result comes with its route
 * and at most the outcome-dependent hold; a missing result says why.
 */
export function checkOutcome(row: Pick<ShotAnalysisRow, "id" | "outcome">): void {
  const { result, kind, source, holdReason } = row.outcome;
  const consistent =
    result === null
      ? kind === "unavailable" && source === null && holdReason !== null
      : kind !== "unavailable" && source !== null && (holdReason === null || holdReason === OUTCOME_DEPENDENT_CONFIRMATION);
  if (!consistent) throw new Error(`Shot ${row.id} has an inconsistent outcome ${JSON.stringify(row.outcome)}.`);
}

export const SHOT_RESULT_LABEL: Record<ShotResult, string> = {
  legal: "イン",
  other: "その他",
  net_error: "ネット",
  out_long: "バックアウト",
  out_wide: "サイドアウト",
  out_both: "バック＋サイドアウト",
};

/** Where an adopted result comes from (`outcome.source`). Unknown routes are shown as they are. */
const OUTCOME_SOURCE_LABEL: Record<string, string> = {
  reviewed_terminal_cause: "ポイントの終わり方の確認",
  outcome_gt_terminal_cause: "ポイントの終わり方の正解ラベル",
  geometry_line_call_candidate: "着地点からの自動判定",
  continued_play: "次の打球が続いた",
  estimated_opponent_reply: "相手の返球から推定",
  estimated_shot_failure: "ネット停止・自陣バウンドから推定",
  annotated_net_stop: "ネットで止まった記録",
  point_rule_terminal_cause: "ポイントの流れからの推定",
};

export function outcomeSourceLabel(source: string): string {
  return OUTCOME_SOURCE_LABEL[source] ?? source;
}

/** The attribution and stroke used by the practical cells and the `/shots` filter. */
export function practicalShotPopulation(row: ShotAnalysisRow): NonNullable<ShotAnalysisRow["practicalPopulation"]> | null {
  if (row.practicalPopulation !== undefined) return row.practicalPopulation;
  if (row.practicalZoneSources !== undefined) return null;
  return { side: row.hitter.side, playerId: row.hitter.playerId, stroke: row.stroke };
}

/** Rows belonging to one practical subject and condition. */
export function rowsUnder(rows: ShotAnalysisRow[], subject: MetricSubject, { stroke, zone }: ShotConditionParts): ShotAnalysisRow[] {
  return rows.filter((row) => {
    const population = practicalShotPopulation(row);
    return population !== null && matchesSubject(subject, population.side, population.playerId)
      && (stroke === undefined || population.stroke === stroke)
      && (zone === undefined || row.practicalZone === zone);
  });
}

const ERROR_RATE: Record<"miss" | ShotError, readonly ShotMiss[]> = {
  miss: SHOT_MISSES,
  net_error: ["net_error"],
  out_long: ["out_long"],
  out_wide: ["out_wide"],
  out_both: ["out_both"],
};

/**
 * The shots behind a rate cell, in four disjoint groups. Only the counted
 * shots and the ranged ones move the value; the held and uncertain ones are
 * left out of both its value and its range. The first three are counted from
 * the rows; only the uncertain shots, which no row under the condition shows,
 * come from the cell.
 */
export interface RatePopulation {
  /** Rows whose result the rate counts. */
  counted: number;
  /** Counted rows with the rate's error. */
  errors: number;
  /** Rows the rate excluded because only one outcome could be confirmed; a range runs over their results. */
  ranged: number;
  /** Other rows under the condition whose result the rate holds as unknown. */
  held: number;
  /** Shots that might belong to the condition: their pair or zone is unresolved. */
  uncertain: number;
}

/** Shots a cell holds as unresolved: its unknown shots and its outcome-dependent exclusions. */
function countBy(values: string[]): Map<string, number> {
  const counts = new Map<string, number>();
  for (const v of values) counts.set(v, (counts.get(v) ?? 0) + 1);
  return counts;
}

/**
 * The population of a rate cell, counted from the rows under the same side and
 * condition and checked against the cell's evidence. `errors` are the results
 * the rate counts as its error; `label` names the rate in an error. The rows
 * must give the cell's denominator and
 * numerator, every outcome-dependent exclusion of the cell by its reason, and
 * no more held shots of a reason than the cell holds as unknown; otherwise the
 * rows and the cell describe different shots, and this throws.
 */
export function ratePopulation(
  { evidence }: ShotCell,
  rows: ShotAnalysisRow[],
  errors: readonly ShotMiss[] = SHOT_MISSES,
  label = "rate",
): RatePopulation {
  const counted = rows.filter((r) => shotOutcomeGroup(r.outcome) !== "unresolved");
  const hits = counted.filter((r) => (errors as readonly (string | null)[]).includes(r.outcome.result)).length;
  const ranged = rows.filter((r) => isRangedOutcome(r.outcome));
  const held = rows.filter((r) => shotOutcomeGroup(r.outcome) === "unresolved" && !isRangedOutcome(r.outcome));
  const disagree = (what: string) => new Error(`Shot rows disagree with the ${label}: ${what}.`);
  if (counted.length !== evidence.denominator || hits !== evidence.numerator) {
    throw disagree(`${counted.length} rows with a counted result and ${hits} with the error, the cell counts ${evidence.denominator} and ${evidence.numerator}`);
  }
  const heldReason = (r: ShotAnalysisRow) => {
    if (r.outcome.holdReason === null) throw new Error(`Shot ${r.id} has no result and no hold reason.`);
    return r.outcome.holdReason;
  };
  // Every exclusion that moves the range is a row under the condition, with the same reason.
  const rangedBy = countBy(ranged.map(heldReason));
  for (const reason of OUTCOME_DEPENDENT_EXCLUSIONS) {
    const rowsOf = rangedBy.get(reason) ?? 0;
    const cellOf = evidence.excludedByReason[reason] ?? 0;
    if (rowsOf !== cellOf) throw disagree(`${rowsOf} rows and ${cellOf} cell exclusions held as ${reason}`);
  }
  // A held row is one of the cell's unknown shots, under the reason its outcome gives.
  for (const [reason, rowsOf] of countBy(held.map(heldReason))) {
    const cellOf = evidence.unknownByReason[reason] ?? 0;
    if (rowsOf > cellOf) throw disagree(`${rowsOf} rows held as ${reason}, the cell holds ${cellOf} as unknown`);
  }
  const uncertain = evidence.unknownCount - held.length;
  if (uncertain < 0) throw disagree(`${held.length} held rows, the cell holds ${evidence.unknownCount} as unknown`);
  return { counted: counted.length, errors: hits, ranged: ranged.length, held: held.length, uncertain };
}

/**
 * The shots behind a mean cell. The stored mean and the strip of dots count
 * different things: the mean adopts the measurements the analytics took, the
 * dots are the rows that can show their value. A row without court
 * coordinates has no contact, so its height cannot be drawn although the mean
 * may have adopted it.
 */
export interface MeanPopulation {
  /** Rows under the condition with a value to draw. */
  plotted: number;
  /** Measurements the stored mean adopted. */
  adopted: number;
  /** Rows under the condition the mean did not adopt: not measured, or held (a contact that is not certain). */
  held: number;
  /** Shots that might belong to the condition: their pair or zone is unresolved. */
  uncertain: number;
}

/** The population of a mean cell, from its evidence and the drawable values of the rows under the same side and condition. */
export function meanPopulation({ evidence }: ShotCell, drawable: (number | null)[]): MeanPopulation {
  const practical = evidence.practical;
  const held = drawable.length - practical.denominator;
  const uncertain = practical.unknownCount - held;
  // A mean adopts only shots of its condition, and every row it did not adopt is one of its unknown shots.
  if (held < 0 || uncertain < 0) {
    throw new Error(`A mean adopts ${practical.denominator} of ${drawable.length} rows and holds ${practical.unknownCount} shots.`);
  }
  return { plotted: drawable.filter((v) => v !== null).length, adopted: practical.denominator, held, uncertain };
}

function checkPracticalRate(
  cell: ShotCell, rows: ShotAnalysisRow[], errors: readonly ShotMiss[], zone: ContactZone | undefined, label: string,
) {
  const { numerator, denominator, unknownCount, estimatedCount, bySource } = cell.evidence.practical;
  const counted = rows.flatMap((row) => row.practicalOutcome === null ? [] : [{
    result: row.practicalOutcome.result,
    sources: zone === undefined ? row.practicalOutcome.sources : [
      ...row.practicalOutcome.sources,
      ...(row.practicalZoneSources ?? (row.zone === null ? ["nearest_bin" as const] : [])),
    ],
  }]);
  const hits = counted.filter(({ result }) => (errors as readonly string[]).includes(result)).length;
  const sources = counted.map((row) => row.sources);
  const rowsBySource = countBy(sources.flatMap((item) => [...new Set(item)]));
  if (
    counted.length !== denominator || hits !== numerator
    || rows.length - counted.length > unknownCount
    || sources.filter((item) => item.length > 0).length !== estimatedCount
    || rowsBySource.size !== Object.keys(bySource).length
    || [...rowsBySource].some(([source, count]) => bySource[source as PracticalSource] !== count)
  ) {
    throw new Error(`Shot rows disagree with the practical ${label}.`);
  }
}

/**
 * Checks that the rows and the cells describe the same shots, and stops only
 * on what the contract rules out: every rate's population counts from the
 * rows as its evidence says (`ratePopulation`), whatever the kind of the
 * value; the five rates share one population (one confirmation policy); a
 * mean holds every row it did not adopt, and adopts no speed a row lacks. A
 * mean may adopt more heights than the rows can draw: a row without court
 * coordinates hides its contact height.
 */
export function checkRowsAgainstCells(table: ShotMetricTable, rows: ShotAnalysisRow[]): void {
  for (const side of Object.keys(table) as MetricSubject[]) {
    for (const condition of shotConditions()) {
      const key = shotConditionKey(condition);
      const under = rowsUnder(rows, side, condition);
      const strictRows = rows.filter((row) => row.strictCandidate !== false
        && matchesSubject(side, row.hitter.side, row.hitter.playerId)
        && (condition.stroke === undefined || row.stroke === condition.stroke)
        && (condition.zone === undefined || row.zone === condition.zone));
      const cells = table[side][key];
      const shared = (cell: ShotCell) => [cell.evidence.denominator, cell.evidence.unknownCount, dependentExclusions(cell.evidence)].join("/");
      for (const [rate, errors] of Object.entries(ERROR_RATE)) {
        const cell = rate === "miss" ? cells.miss : cells.errors[rate as ShotError];
        const label = `${rate} rate of side ${side} under ${key}`;
        ratePopulation(cell, strictRows, errors, label);
        checkPracticalRate(cell, under, errors, condition.zone, label);
        if (shared(cell) !== shared(cells.miss)) {
          throw new Error(`The ${rate} rate of side ${side} under ${key} counts other shots than its miss rate.`);
        }
      }
      // The row's speed is the measurement the mean reads, so a mean cannot adopt a speed no row has.
      const speeds = under.filter((r) => r.speedKmh !== null).length;
      if (cells.speed.evidence.practical.denominator > speeds) {
        throw new Error(`The mean speed of side ${side} under ${key} adopts ${cells.speed.evidence.practical.denominator} speeds of ${speeds} rows with one.`);
      }
      meanPopulation(cells.speed, under.map((r) => r.speedKmh));
      meanPopulation(cells.height, under.map((r) => r.contact?.heightM ?? null));
    }
  }
}

/** True when the shot counts towards the five-stroke comparison. */
export function isAnalysisStroke(stroke: ShotAnalysisRow["stroke"]): stroke is AnalysisStroke {
  return stroke !== null && (ANALYSIS_STROKES as readonly string[]).includes(stroke);
}
