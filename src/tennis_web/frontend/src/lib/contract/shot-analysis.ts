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
  ShotAnalysisRow,
  ShotPage,
  SideId,
  TerminalCause,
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

/** Error results that make up `shot.miss_rate`, in the order the screens list them. */
export const SHOT_ERRORS = ["net_error", "out_long", "out_wide", "out_both"] as const satisfies readonly TerminalCause[];
export type ShotError = (typeof SHOT_ERRORS)[number];

const ERROR_METRIC: Record<ShotError, string> = {
  net_error: "shot.net_error_rate",
  out_long: "shot.out_long_rate",
  out_wide: "shot.out_wide_rate",
  out_both: "shot.out_both_rate",
};

export const SHOT_METRIC_UNITS: Record<string, MetricUnit> = {
  "shot.miss_rate": "ratio",
  ...Object.fromEntries(Object.values(ERROR_METRIC).map((id) => [id, "ratio" as const])),
  "shot.mean_speed": "kmh",
  "shot.mean_contact_height": "m",
};

export type ShotCondition = { stroke?: AnalysisStroke; zone?: ContactZone };

/** Stable condition key of a `shot.*` cell: stroke first, then zone. */
export function shotConditionKey({ stroke, zone }: ShotCondition): string {
  const parts = [stroke && `stroke=${stroke}`, zone && `zone=${zone}`].filter(Boolean);
  if (parts.length === 0) throw new Error("A shot condition needs a stroke, a zone or both.");
  return parts.join("&");
}

/** Every condition the contract fills: each stroke, each zone, and each pair. */
export function shotConditions(): ShotCondition[] {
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
export type ShotMetricTable = Record<SideId, Record<string, ShotCellSet>>;

/**
 * Collects the `shot.*` cells of a match. Returns null when the generation has
 * no shot analysis at all, and throws when it has some but not every cell the
 * contract promises, so a gap never shows up as an empty chart.
 */
export function shotMetricTable({ metricDefinitions, metrics }: Pick<MatchDetail, "metricDefinitions" | "metrics">): ShotMetricTable | null {
  const ids = Object.keys(SHOT_METRIC_UNITS);
  const defined = metricDefinitions.filter((d) => d.id in SHOT_METRIC_UNITS);
  if (defined.length === 0) return null;
  for (const id of ids) {
    const definition = defined.find((d) => d.id === id);
    if (!definition) throw new Error(`Shot analysis is missing the definition ${id}.`);
    if (definition.scope !== "side" || definition.unit !== SHOT_METRIC_UNITS[id]) {
      throw new Error(`Shot analysis definition ${id} must be side-scoped in ${SHOT_METRIC_UNITS[id]}.`);
    }
  }

  const known = new Set(shotConditions().map(shotConditionKey));
  const cells = new Map<string, MetricCell>();
  for (const cell of metrics) {
    if (!(cell.metricId in SHOT_METRIC_UNITS)) continue;
    if (cell.side === null || cell.condition === null || !known.has(cell.condition)) {
      throw new Error(`Unexpected shot analysis cell ${cell.metricId} side=${cell.side} condition=${cell.condition}.`);
    }
    const key = JSON.stringify([cell.metricId, cell.side, cell.condition]);
    if (cells.has(key)) throw new Error(`Duplicate shot analysis cell ${key}.`);
    cells.set(key, cell);
  }
  const value = (metricId: string, side: SideId, condition: string): MetricValue => {
    const cell = cells.get(JSON.stringify([metricId, side, condition]));
    if (!cell) throw new Error(`Shot analysis cell ${metricId} side=${side} condition=${condition} is missing.`);
    return cell.value;
  };

  const table = { A: {}, B: {} } as ShotMetricTable;
  for (const side of ["A", "B"] as const) {
    for (const condition of known) {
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
    shots.push(...page.shots);
  }
  if (shots.length !== first.total) throw new Error(`Read ${shots.length} shots of ${first.total}.`);
  if (new Set(shots.map((s) => s.id)).size !== shots.length) throw new Error("Shot pages repeat a shot.");
  return { generation: first.generation, zoneVersion: first.zoneVersion, coverage: first.coverage, shots };
}

/** True when the shot counts towards the five-stroke comparison. */
export function isAnalysisStroke(stroke: ShotAnalysisRow["stroke"]): stroke is AnalysisStroke {
  return stroke !== null && (ANALYSIS_STROKES as readonly string[]).includes(stroke);
}

/** Plain-language reasons for shots left out of a stroke or a zone. Unknown codes are shown as they are. */
const REASON_LABEL: Record<string, string> = {
  contact_coordinates_missing: "打った位置がない",
  contact_zone_boundary_spanned: "エリアの境目で決められない",
  contact_zone_window_incomplete: "打った瞬間の前後が欠けている",
  contact_zone_not_generated: "エリアが未計算",
  contact_zone_unresolved: "エリアを決められない",
  overlapping_contact_zones_conflict: "観測によってエリアが食い違う",
  shot_geometry_missing: "打球の位置データがない",
  shot_subtype_unknown: "打ち方の判定がない",
  trajectory_not_generated: "軌道が未計算",
  ball_track_missing: "ボールを追えていない",
  serve_attempt: "サーブ（別の画面で扱います）",
  team_end_unresolved: "コートの向きを決められない",
};

export function reasonLabel(code: string): string {
  return REASON_LABEL[code] ?? code;
}
