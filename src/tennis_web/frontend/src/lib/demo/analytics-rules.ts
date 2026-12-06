/**
 * The demo's copy of the analytics rules behind the shot analysis (#3590). It
 * is the only place the demo restates main's Python rules:
 *
 * - `ContactFacts`: what the rules read of a contact (`statistics_inputs.Contact`).
 * - `adoptOutcome`: `statistics_line_calls.geometry_line_evidence` and
 *   `shot_outcomes.shot_analysis_outcome`, the outcome a row shows and the
 *   miss rates count. Only an observed landing gives a line call.
 * - `population`: `statistics._shot_population`, whether a shot belongs to a
 *   side and condition, might belong (unknown) or is outside (excluded).
 * - `shotSample`: `statistics._shot_sample`, the entry every cell takes:
 *   the population first, then `_shot_miss_sample` (`rateSample`) or
 *   `_shot_measurement` (`meanSample`).
 * - `SHOT_RATE_ERRORS`: `shot_analysis.SHOT_MISS_RESULTS`, the results each
 *   rate counts as its error.
 * - `cellOf`: `statistics._cell` and `backend.snapshots.metric_value`.
 *
 * `src/tennis_web/tests/demo-analytics-rules.json` holds representative cases
 * with the results main's Python gives. `tests/demo-analytics-rules.test.ts`
 * runs them through this file and `test_demo_analytics_rules.py` beside the
 * table through main's functions, so the copy cannot drift from main unnoticed.
 */
import {
  isAnalysisStroke,
  OUTCOME_DEPENDENT_CONFIRMATION,
  OUTCOME_DEPENDENT_EXCLUSIONS,
  SHOT_ERRORS,
  type ShotConditionParts,
  type ShotError,
} from "@/lib/contract/shot-analysis";
import type { ServeMetricSpec } from "@/lib/contract/serve-analysis";
import type {
  ContactZone,
  MetricEvidence,
  MetricValue,
  ServeAnalysisRow,
  ShotAnalysisMetricId,
  ShotAnalysisOutcome,
  ShotRole,
  SideId,
  StrokeType,
} from "@/lib/contract/types";

type Result = NonNullable<ShotAnalysisOutcome["result"]>;

export const CONTACT_NOT_CERTAIN = "contact_not_certain";
/** Exclusion of a serve: the serve analysis takes it, the shot analysis leaves it out. */
export const SERVE_ATTEMPT = "serve_attempt";
/** `geometry.SERVE_SUBTYPES` as strokes: a contact of these strokes is a serve whatever its role. */
const SERVE_STROKES: readonly (StrokeType | null)[] = ["serve_overhead", "serve_underhand"];
/** Hold of a contact whose landing S4 did not observe: either outcome stays possible. */
export const GEOMETRY_LANDING_MISSING = "geometry_landing_outcome_dependent_missing";

/** S4's line test of a landing. */
export type LandingResult = "in" | "out_long" | "out_wide" | "out_both" | "uncertain";
/** Annotation routes that record a shot's immediate result. Only a reviewed ending is independent of the result. */
export type ImmediateRoute = "reviewed_terminal_cause" | "continued_play" | "annotated_net_stop";

/** A measurement of S4 and whether its source was observed. */
export interface Measurement {
  value: number;
  source: "observed" | "estimated";
}

/** What the analytics knows about a contact when it builds the shot cells. */
export interface ContactFacts {
  /** `Contact.team`: the pair the contact is attributed to, and why it is missing. */
  team: SideId | null;
  teamMissingReason: string | null;
  /** `Contact.stroke` and `Contact.role`. */
  stroke: StrokeType | null;
  role: ShotRole | null;
  /** `Contact.zone`: the contact zone, or why it is missing. */
  zone: ContactZone | null;
  zoneMissingReason: string | null;
  /** `Contact.eligibility_reason`, such as a contact that is not certain. */
  eligibility: string | null;
  /** The immediate result an annotation route recorded, if any. */
  immediate: { result: Result; route: ImmediateRoute } | null;
  /** S4's landing: observed or estimated, with its line test; null when there is none. */
  landing: { source: "observed" | "estimated"; result: LandingResult } | null;
  /** S4's outgoing speed and contact height. */
  speed: Measurement | null;
  height: Measurement | null;
}

/** `geometry_line_evidence`: an estimated landing is no evidence, so it leaves the landing missing. */
function lineEvidence(landing: ContactFacts["landing"]): { call: Exclude<LandingResult, "uncertain"> | null; hold: string | null } {
  if (landing === null || landing.source !== "observed") return { call: null, hold: GEOMETRY_LANDING_MISSING };
  if (landing.result === "uncertain") return { call: null, hold: "geometry_line_call_uncertain" };
  return { call: landing.result, hold: null };
}

const unavailableOutcome = (holdReason: string): ShotAnalysisOutcome => ({ result: null, kind: "unavailable", source: null, holdReason });

/**
 * `shot_analysis_outcome`: a contact that is not eligible, or whose role and
 * stroke are both unknown, has none; a reviewed ending decides; otherwise an
 * observed line call decides unless it contradicts the recorded result;
 * otherwise a result recorded by a route that can confirm only one outcome is
 * held.
 */
export function adoptOutcome({ eligibility, role, stroke, immediate, landing }: ContactFacts): ShotAnalysisOutcome {
  if (eligibility !== null) return unavailableOutcome(eligibility);
  if (role === null && stroke === null) return unavailableOutcome("shot_role_unknown");
  const line = lineEvidence(landing);
  const independent = immediate?.route === "reviewed_terminal_cause";
  if (line.call !== null && !independent) {
    const candidate: Result = line.call === "in" ? "legal" : line.call;
    if (immediate !== null && immediate.result !== candidate) return unavailableOutcome("geometry_conflicts_with_shot_outcome");
    return { result: candidate, kind: "reference", source: "geometry_line_call_candidate", holdReason: null };
  }
  if (immediate === null) return unavailableOutcome(line.hold ?? "immediate_result_unknown");
  return {
    result: immediate.result,
    kind: independent ? "confirmed" : "reference",
    source: immediate.route,
    holdReason: independent ? null : OUTCOME_DEPENDENT_CONFIRMATION,
  };
}

/** One shot as a statistic sees it: counted (with its error or measurement), unknown, or outside the population. */
export type Sample =
  | { kind: "counted"; hit: boolean; measurement: number | null; reference: boolean }
  | { kind: "unknown"; reason: string }
  | { kind: "excluded"; reason: string };

export const unknownSample = (reason: string): Sample => ({ kind: "unknown", reason });
export const excludedSample = (reason: string): Sample => ({ kind: "excluded", reason });

/**
 * `_shot_population` for a team and condition, in its order: a serve
 * (`Contact.analysis_exclusion`), other strokes, bins and pairs are outside; a
 * shot that might belong (not eligible, role unknown, zone or pair unresolved)
 * is unknown. Returns null for a shot that belongs.
 */
export function population(shot: ContactFacts, side: SideId, { stroke, zone }: ShotConditionParts): Sample | null {
  if (shot.role === "serve" || SERVE_STROKES.includes(shot.stroke)) return excludedSample(SERVE_ATTEMPT);
  if (stroke !== undefined && !isAnalysisStroke(shot.stroke)) return excludedSample(shot.stroke === "volley_center" ? "volley_center" : "shot_subtype_unknown");
  if ((stroke !== undefined && shot.stroke !== stroke) || (zone !== undefined && shot.zone !== null && shot.zone !== zone)) return excludedSample("other_bin");
  if (shot.team !== null && shot.team !== side) return excludedSample("other_shot_subject");
  if (shot.eligibility !== null) return unknownSample(shot.eligibility);
  if (shot.role === null && shot.stroke === null) return unknownSample("shot_role_unknown");
  if (zone !== undefined && shot.zone === null) {
    if (shot.zoneMissingReason === null) throw new Error("A contact without a zone needs the reason.");
    return unknownSample(shot.zoneMissingReason);
  }
  if (shot.team === null) return unknownSample(shot.teamMissingReason ?? "shot_team_unknown");
  return null;
}

/** The results each rate counts as its error; every other counted result is in. */
export const SHOT_RATE_ERRORS = {
  "shot.miss_rate": SHOT_ERRORS,
  "shot.net_error_rate": ["net_error"],
  "shot.out_long_rate": ["out_long"],
  "shot.out_wide_rate": ["out_wide"],
  "shot.out_both_rate": ["out_both"],
} as const satisfies Partial<Record<ShotAnalysisMetricId, readonly ShotError[]>>;

export type ShotRateId = keyof typeof SHOT_RATE_ERRORS;
export type ShotMeanId = Exclude<ShotAnalysisMetricId, ShotRateId>;

function isRateId(metricId: ShotAnalysisMetricId): metricId is ShotRateId {
  return metricId in SHOT_RATE_ERRORS;
}

/** `_shot_miss_sample`: a hold the outcome can still decide (outcome-dependent) is excluded, any other hold is unknown. */
export function rateSample({ result, kind, holdReason }: ShotAnalysisOutcome, errors: readonly string[]): Sample {
  if (holdReason !== null) return OUTCOME_DEPENDENT_EXCLUSIONS.has(holdReason) ? excludedSample(holdReason) : unknownSample(holdReason);
  if (result === null) throw new Error("An outcome needs a result or a hold reason.");
  return { kind: "counted", hit: errors.includes(result), measurement: null, reference: kind !== "confirmed" };
}

/** `_shot_measurement`: a measurement from an estimated source makes the mean a reference. */
export function meanSample(metricId: ShotMeanId, shot: ContactFacts): Sample {
  const speed = metricId === "shot.mean_speed";
  const measurement = speed ? shot.speed : shot.height;
  if (measurement === null) return unknownSample(speed ? "outgoing_speed_missing" : "contact_height_missing");
  return { kind: "counted", hit: true, measurement: measurement.value, reference: measurement.source !== "observed" };
}

/** `_shot_sample`: the sample of one contact in one cell, the population first. */
export function shotSample(metricId: ShotAnalysisMetricId, shot: ContactFacts, side: SideId, condition: ShotConditionParts): Sample {
  const held = population(shot, side, condition);
  if (held !== null) return held;
  return isRateId(metricId) ? rateSample(adoptOutcome(shot), SHOT_RATE_ERRORS[metricId]) : meanSample(metricId, shot);
}

/** `_serve_analysis_sample`: lets and known outsiders are excluded before holding unresolved facts. */
export function serveSample(serve: ServeAnalysisRow, side: SideId, spec: ServeMetricSpec): Sample {
  if (serve.result === "let") return excludedSample("service_let");
  if (serve.serverTeam !== null && serve.serverTeam !== side) return excludedSample("other_service_team");
  if ((serve.serveSide !== null && serve.serveSide !== spec.bins.serve_side) ||
      (serve.pointOutcome !== null && serve.pointOutcome !== spec.bins.point_outcome)) {
    return excludedSample("outside_serve_condition");
  }
  const hold = serve.resultMissingReason ?? serve.serveSideMissingReason ?? serve.pointOutcomeMissingReason;
  if (hold !== null) return unknownSample(hold);
  switch (spec.id) {
    case "serve.mean_speed":
      return serve.speedKmh === null
        ? unknownSample(serve.speedMissingReason!)
        : { kind: "counted", hit: true, measurement: serve.speedKmh, reference: true };
    case "serve.course_share":
      return serve.course === null
        ? unknownSample(serve.courseMissingReason!)
        : { kind: "counted", hit: serve.course === spec.bins.serve_course, measurement: null, reference: true };
    case "serve.type_share":
      return serve.serveType === null
        ? unknownSample(serve.serveTypeMissingReason!)
        : { kind: "counted", hit: serve.serveType === spec.bins.serve_type, measurement: null, reference: true };
  }
}

function tally(samples: Sample[], kind: "unknown" | "excluded"): Record<string, number> {
  const counts: Record<string, number> = {};
  for (const sample of samples) if (sample.kind === kind) counts[sample.reason] = (counts[sample.reason] ?? 0) + 1;
  return Object.fromEntries(Object.entries(counts).sort(([a], [b]) => a.localeCompare(b)));
}

/** The fields of the evidence that do not come from the samples. */
export type EvidenceBase = Omit<
  MetricEvidence,
  "status" | "estimateKind" | "numerator" | "denominator" | "unknownCount" | "unknownByReason" | "excludedByReason"
>;

/**
 * `_cell` and `metric_value`: a rate with an outcome-dependent exclusion is a
 * range even when nothing was counted; otherwise any counted reference makes a
 * reference value, and only an exact, complete count with nothing unresolved
 * is confirmed.
 */
export function cellOf(samples: Sample[], rate: boolean, base: EvidenceBase): { value: MetricValue; evidence: MetricEvidence } {
  const counted = samples.flatMap((s) => (s.kind === "counted" ? [s] : []));
  const unknownByReason = tally(samples, "unknown");
  const excludedByReason = tally(samples, "excluded");
  const unknownCount = Object.values(unknownByReason).reduce((a, b) => a + b, 0);
  const dependent = Object.entries(excludedByReason).reduce((a, [reason, n]) => a + (OUTCOME_DEPENDENT_EXCLUSIONS.has(reason) ? n : 0), 0);
  const d = counted.length;
  const n = counted.filter((s) => s.hit).length;
  const status = d === 0 ? "unavailable" : unknownCount > 0 ? "partial" : "complete";
  const unresolved = unknownCount + dependent;
  let value: MetricValue;
  let estimateKind: MetricEvidence["estimateKind"];
  if (rate && dependent > 0) {
    estimateKind = "bounds";
    value = { kind: "interval", low: n / (d + dependent), high: (n + dependent) / (d + dependent), reference: null, denominator: d, unresolved };
  } else if (d > 0) {
    estimateKind = counted.some((s) => s.reference) ? "reference" : "exact";
    const v = rate ? n / d : counted.reduce((a, s) => a + (s.measurement ?? 0), 0) / d;
    value =
      estimateKind === "exact" && status === "complete" && unresolved === 0
        ? { kind: "confirmed", value: v, numerator: n, denominator: d }
        : { kind: "reference", value: v, numerator: n, denominator: d, unresolved };
  } else {
    estimateKind = "unavailable";
    const reasons = [...new Set([...Object.keys(unknownByReason), ...Object.keys(excludedByReason)])].sort();
    value = { kind: "unavailable", reason: reasons.length > 0 ? reasons.join(", ") : "no_resolved_observations" };
  }
  return { value, evidence: { ...base, status, estimateKind, numerator: n, denominator: d, unknownCount, unknownByReason, excludedByReason } };
}
