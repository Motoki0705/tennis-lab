/**
 * Stroke and contact-zone analysis contract (#3590): the five stroke types,
 * the contact zones of `contact_zone.v1`, the `shot.*` metric IDs and their
 * condition keys. The screens look cells up here and never compute a rate.
 */
import { COURT } from "@/lib/court/geometry";
import type {
  AnalysisStroke,
  ContactZone,
  MatchDetail,
  MetricCell,
  MetricUnit,
  MetricValue,
  ShotAnalysisMetricId,
  ShotAnalysisOutcome,
  ShotAnalysisRow,
  ShotCondition,
  ShotPage,
  SideId,
} from "./types";

export const ANALYSIS_STROKES: readonly AnalysisStroke[] = ["forehand", "backhand", "volley_forehand", "volley_backhand", "smash"];

/** Ordered from the net to behind the baseline. */
export const CONTACT_ZONES: readonly ContactZone[] = ["net_front", "service_line", "midcourt", "baseline", "behind_baseline"];

export const CONTACT_ZONE_VERSION = "contact_zone.v1" as const;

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

/** Error results that make up `shot.miss_rate`, in the order the screens list them. */
export const SHOT_ERRORS = ["net_error", "out_long", "out_wide", "out_both"] as const satisfies readonly ShotResult[];
export type ShotError = (typeof SHOT_ERRORS)[number];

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

/** The metric cells of one side under one condition. */
export interface ShotCellSet {
  miss: MetricValue;
  errors: Record<ShotError, MetricValue>;
  speed: MetricValue;
  height: MetricValue;
}

/** `shot.*` cells by side and condition key. */
export type ShotMetricTable = Record<SideId, Record<ShotCondition, ShotCellSet>>;

/**
 * Collects the `shot.*` cells of a match. Returns null when the generation has
 * no shot analysis at all, and throws when it has some but not every cell the
 * contract promises, so a gap never shows up as an empty chart.
 */
export function shotMetricTable({ metricDefinitions, metrics }: Pick<MatchDetail, "metricDefinitions" | "metrics">): ShotMetricTable | null {
  const ids = Object.keys(SHOT_METRIC_UNITS) as ShotAnalysisMetricId[];
  const defined = metricDefinitions.filter((d) => isShotMetric(d.id));
  if (defined.length === 0) return null;
  for (const id of ids) {
    const definition = defined.find((d) => d.id === id);
    if (!definition) throw new Error(`Shot analysis is missing the definition ${id}.`);
    if (definition.scope !== "side" || definition.unit !== SHOT_METRIC_UNITS[id]) {
      throw new Error(`Shot analysis definition ${id} must be side-scoped in ${SHOT_METRIC_UNITS[id]}.`);
    }
  }

  const known = new Set<string>(shotConditions().map(shotConditionKey));
  const cells = new Map<string, MetricCell>();
  for (const cell of metrics) {
    if (!isShotMetric(cell.metricId)) continue;
    if (cell.side === null || cell.condition === null || !known.has(cell.condition)) {
      throw new Error(`Unexpected shot analysis cell ${cell.metricId} side=${cell.side} condition=${cell.condition}.`);
    }
    const key = JSON.stringify([cell.metricId, cell.side, cell.condition]);
    if (cells.has(key)) throw new Error(`Duplicate shot analysis cell ${key}.`);
    cells.set(key, cell);
  }
  const value = (metricId: ShotAnalysisMetricId, side: SideId, condition: ShotCondition): MetricValue => {
    const cell = cells.get(JSON.stringify([metricId, side, condition]));
    if (!cell) throw new Error(`Shot analysis cell ${metricId} side=${side} condition=${condition} is missing.`);
    return cell.value;
  };

  const table = { A: {}, B: {} } as ShotMetricTable;
  for (const side of ["A", "B"] as const) {
    for (const condition of shotConditions().map(shotConditionKey)) {
      table[side][condition] = {
        miss: value("shot.miss_rate", side, condition),
        errors: Object.fromEntries(SHOT_ERRORS.map((e) => [e, value(ERROR_METRIC[e], side, condition)])) as Record<ShotError, MetricValue>,
        speed: value("shot.mean_speed", side, condition),
        height: value("shot.mean_contact_height", side, condition),
      };
    }
  }
  return table;
}

/** All rows of a match's shot analysis, gathered from every page. */
export interface ShotAnalysis {
  generation: string;
  zoneVersion: typeof CONTACT_ZONE_VERSION;
  coverage: ShotPage["coverage"];
  shots: ShotAnalysisRow[];
}

/** Joins the pages of `/shots` and rejects pages that disagree with each other. */
export function joinShotPages(pages: ShotPage[]): ShotAnalysis {
  const [first] = pages;
  if (!first) throw new Error("Shot analysis needs at least one page.");
  const shots: ShotAnalysisRow[] = [];
  for (const page of pages) {
    if (page.zoneVersion !== CONTACT_ZONE_VERSION) throw new Error(`Unsupported contact zone version ${page.zoneVersion}.`);
    if (page.generation !== first.generation || page.total !== first.total) {
      throw new Error("Shot pages changed while they were read; reload the match.");
    }
    if (page.offset !== shots.length) throw new Error(`Shot page offset ${page.offset} does not follow ${shots.length} rows.`);
    page.shots.forEach(checkOutcome);
    shots.push(...page.shots);
  }
  if (shots.length !== first.total) throw new Error(`Read ${shots.length} shots of ${first.total}.`);
  if (new Set(shots.map((s) => s.id)).size !== shots.length) throw new Error("Shot pages repeat a shot.");
  return { generation: first.generation, zoneVersion: first.zoneVersion, coverage: first.coverage, shots };
}

/**
 * Hold reason of a result whose only evidence can confirm one outcome (a rally
 * that went on proves the ball was in, a net stop proves only a net error).
 * The miss rates count such shots as unresolved.
 */
export const OUTCOME_DEPENDENT_CONFIRMATION = "outcome_dependent_confirmation";

/** How a shot's outcome counts in `shot.miss_rate`, by the analytics' own rule. */
export type ShotOutcomeGroup = "miss" | "legal" | "unresolved";

export function shotOutcomeGroup({ result, holdReason }: ShotAnalysisOutcome): ShotOutcomeGroup {
  if (result === null || holdReason !== null) return "unresolved";
  return result === "legal" ? "legal" : "miss";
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
  annotated_net_stop: "ネットで止まった記録",
  point_rule_terminal_cause: "ポイントの流れからの推定",
};

export function outcomeSourceLabel(source: string): string {
  return OUTCOME_SOURCE_LABEL[source] ?? source;
}

/** Rows of one side under one condition, as `/shots` filters them: the side is the shot's own attribution. */
export function rowsUnder(rows: ShotAnalysisRow[], side: SideId, { stroke, zone }: ShotConditionParts): ShotAnalysisRow[] {
  return rows.filter((r) => r.hitter.side === side && (!stroke || r.stroke === stroke) && (!zone || r.zone === zone));
}

const ERROR_RATE: Record<"miss", readonly ShotError[]> & Record<ShotError, readonly ShotError[]> = {
  miss: SHOT_ERRORS,
  net_error: ["net_error"],
  out_long: ["out_long"],
  out_wide: ["out_wide"],
  out_both: ["out_both"],
};

/**
 * Checks that the rows and the rate cells describe the same shots: a rate's
 * denominator is the rows with a counted result, and an exact or reference
 * numerator is the rows with that error. The cells' `unresolved` also holds
 * shots that might belong to the condition (an unresolved zone or pair), so it
 * is larger than the rows can show and is not compared.
 */
export function checkRowsAgainstCells(table: ShotMetricTable, rows: ShotAnalysisRow[]): void {
  for (const side of ["A", "B"] as const) {
    for (const condition of shotConditions()) {
      const key = shotConditionKey(condition);
      const counted = rowsUnder(rows, side, condition).filter((r) => shotOutcomeGroup(r.outcome) !== "unresolved");
      const cells = table[side][key];
      for (const [rate, errors] of Object.entries(ERROR_RATE)) {
        const value = rate === "miss" ? cells.miss : cells.errors[rate as ShotError];
        const hits = counted.filter((r) => (errors as readonly (string | null)[]).includes(r.outcome.result)).length;
        const agrees =
          value.kind === "unavailable"
            ? counted.length === 0
            : value.denominator === counted.length && (value.kind === "interval" || value.numerator === hits);
        if (!agrees) {
          throw new Error(`Shot rows disagree with the ${rate} rate of side ${side} under ${key}: ${counted.length} rows with a counted result, ${hits} with the error.`);
        }
      }
    }
  }
}

/** True when the shot counts towards the five-stroke comparison. */
export function isAnalysisStroke(stroke: ShotAnalysisRow["stroke"]): stroke is AnalysisStroke {
  return stroke !== null && (ANALYSIS_STROKES as readonly string[]).includes(stroke);
}

/**
 * Plain-language reasons for shots left out of a stroke, a zone or a result.
 * Unknown codes are shown as they are.
 */
const REASON_LABEL: Record<string, string> = {
  // Shots left out of the analysis.
  serve_attempt: "サーブ（別の画面で扱います）",
  excluded_in_v4: "注釈で対象外",
  // Zone.
  contact_coordinates_missing: "打った位置がない",
  contact_zone_boundary_spanned: "エリアの境目にかかる",
  contact_zone_window_incomplete: "打った瞬間の前後が欠けている",
  overlapping_contact_zones_conflict: "重なる記録でエリアが食い違う",
  // Stroke.
  shot_subtype_unknown: "打ち方の判定がない",
  // Result.
  contact_not_certain: "打った瞬間が確かでない",
  overlapping_contact_conflict: "重なる記録で打球が食い違う",
  shot_role_unknown: "打球の役割がわからない",
  overlapping_shot_outcome_conflict: "重なる記録で結果が食い違う",
  geometry_conflicts_with_shot_outcome: "着地判定とほかの記録が食い違う",
  geometry_line_call_uncertain: "ラインぎわで判定できない",
  geometry_landing_outcome_dependent_missing: "着地点が見えていない",
  immediate_result_unknown: "結果の記録がない",
  immediate_confirmation_unknown: "結果を確かめる根拠がない",
  // Trajectory.
  ball_track_missing: "ボールを追えていない",
};

export function reasonLabel(code: string): string {
  return REASON_LABEL[code] ?? code;
}
