/**
 * The demo's copy of the analytics rules behind the shot analysis (#3590). It
 * is the only place the demo restates main's Python rules:
 *
 * - `ContactFacts`: what the rules read of a contact (`statistics_inputs.Contact`).
 * - `adoptOutcome`: `statistics_line_calls.geometry_line_evidence` and
 *   `shot_outcomes.shot_analysis_outcome`, the outcome a row shows and the
 *   miss rates count. Only an observed landing gives a line call.
 * - `population`: `statistics_shot_samples._shot_population`, whether a shot belongs to a
 *   side and condition, might belong (unknown) or is outside (excluded).
 * - `shotSample`: `statistics_shot_samples.shot_sample`, the entry every cell takes:
 *   the population first, then `_shot_miss_sample` (`rateSample`) or
 *   `_shot_measurement` (`meanSample`).
 * - `SHOT_RATE_ERRORS`: `shot_analysis.SHOT_MISS_RESULTS`, the results each
 *   rate counts as its error.
 * - `cellOf`: `statistics_cells.evaluate_cell` and `backend.snapshots.metric_value`.
 *
 * `src/tennis_web/tests/demo-analytics-rules.json` holds representative cases
 * with the results main's Python gives. `tests/demo-analytics-rules.test.ts`
 * runs them through this file and `test_demo_analytics_rules.py` beside the
 * table through main's functions, so the copy cannot drift from main unnoticed.
 */
import {
  CONTACT_ZONES,
  isAnalysisStroke,
  OUTCOME_DEPENDENT_CONFIRMATION,
  OUTCOME_DEPENDENT_EXCLUSIONS,
  SHOT_MISSES,
  ZONE_RANGE,
  type ShotConditionParts,
  type ShotMiss,
} from "@/lib/contract/shot-analysis";
import type { ServeMetricSpec } from "@/lib/contract/serve-analysis";
import type {
  ContactZone,
  MetricEvidence,
  MetricValue,
  PracticalMetricEvidence,
  PracticalSource,
  ServeAnalysisRow,
  ShotAnalysisMetricId,
  ShotAnalysisOutcome,
  ShotAnalysisRow,
  ShotRole,
  SideId,
  StrokeType,
  StrictMetricValue,
} from "@/lib/contract/types";

import { subjectPlayer, type MetricSubject } from "@/lib/contract/metric-subject";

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
  playerId?: string | null;
  /** `Contact.stroke` and `Contact.role`. */
  stroke: StrokeType | null;
  role: ShotRole | null;
  /** `Contact.zone`: the contact zone, or why it is missing. */
  zone: ContactZone | null;
  zoneMissingReason: string | null;
  contactY: number | null;
  /** `Contact.eligibility_reason`, such as a contact that is not certain. */
  eligibility: string | null;
  /** The immediate result an annotation route recorded, if any. */
  immediate: { result: Result; route: ImmediateRoute } | null;
  /** S4's landing: observed or estimated, with its line test; null when there is none. */
  landing: { source: "observed" | "estimated"; result: LandingResult; nominalResult?: Exclude<LandingResult, "uncertain"> } | null;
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

export function practicalZone(shot: ContactFacts): ContactZone | null {
  if (shot.zone !== null) return shot.zone;
  if (
    !["contact_zone_boundary_spanned", "contact_zone_window_incomplete"].includes(shot.zoneMissingReason ?? "")
    || shot.contactY === null || !Number.isFinite(shot.contactY)
  ) return null;
  const y = Math.abs(shot.contactY);
  return CONTACT_ZONES.find((zone) => ZONE_RANGE[zone].from <= y && y < ZONE_RANGE[zone].to) ?? null;
}

export function practicalOutcome(shot: ContactFacts, strict = adoptOutcome(shot)): ShotAnalysisRow["practicalOutcome"] {
  if (strict.result !== null) {
    const sources: PracticalSource[] = strict.holdReason === OUTCOME_DEPENDENT_CONFIRMATION
      ? ["unverified_estimate"]
      : strict.source === "geometry_line_call_candidate" ? ["observed_landing"] : [];
    return { result: strict.result, sources };
  }
  const { landing } = shot;
  if (
    landing === null
    || ![GEOMETRY_LANDING_MISSING, "geometry_line_call_uncertain", "immediate_result_unknown"].includes(strict.holdReason ?? "")
  ) return null;
  const result = landing.result === "uncertain" ? landing.nominalResult : landing.result;
  if (result === undefined) return null;
  const sources: PracticalSource[] = [landing.source === "estimated" ? "estimated_landing" : "observed_landing"];
  if (landing.result === "uncertain") sources.push("nominal_line_call");
  if (landing.source === "estimated" || landing.result === "uncertain") sources.push("unverified_estimate");
  return { result: result === "in" ? "legal" : result, sources };
}

/** One shot as a statistic sees it: counted (with its error or measurement), unknown, or outside the population. */
export type Sample =
  | { kind: "counted"; hit: boolean; measurement: number | null; reference: boolean; sources?: PracticalSource[] }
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
export function population(shot: ContactFacts, subject: MetricSubject, { stroke, zone }: ShotConditionParts, practical = false): Sample | null {
  const actualZone = practical ? practicalZone(shot) : shot.zone;
  const player = subjectPlayer(subject);
  const actor = player === null ? shot.team : shot.playerId ?? null;
  if (shot.role === "serve" || SERVE_STROKES.includes(shot.stroke)) return excludedSample(SERVE_ATTEMPT);
  if (stroke !== undefined && !isAnalysisStroke(shot.stroke)) return excludedSample(shot.stroke === "volley_center" ? "volley_center" : "shot_subtype_unknown");
  if ((stroke !== undefined && shot.stroke !== stroke) || (zone !== undefined && actualZone !== null && actualZone !== zone)) return excludedSample("other_bin");
  if (actor !== null && actor !== (player ?? subject)) return excludedSample("other_shot_subject");
  if (shot.eligibility !== null) return unknownSample(shot.eligibility);
  if (shot.role === null && shot.stroke === null) return unknownSample("shot_role_unknown");
  if (zone !== undefined && actualZone === null) {
    if (shot.zoneMissingReason === null) throw new Error("A contact without a zone needs the reason.");
    return unknownSample(shot.zoneMissingReason);
  }
  if (actor === null) return unknownSample(player === null ? shot.teamMissingReason ?? "shot_team_unknown" : "shot_player_unknown");
  return null;
}

/** The results each rate counts as its error; every other counted result is in. */
export const SHOT_RATE_ERRORS = {
  "shot.miss_rate": SHOT_MISSES,
  "shot.net_error_rate": ["net_error"],
  "shot.out_long_rate": ["out_long"],
  "shot.out_wide_rate": ["out_wide"],
  "shot.out_both_rate": ["out_both"],
} as const satisfies Partial<Record<ShotAnalysisMetricId, readonly ShotMiss[]>>;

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

/** `shot_sample`: the sample of one contact in one cell, the population first. */
export function shotSample(metricId: ShotAnalysisMetricId, shot: ContactFacts, subject: MetricSubject, condition: ShotConditionParts, practical = false): Sample {
  const held = population(shot, subject, condition, practical);
  if (held !== null) return held;
  const zoneSources: PracticalSource[] = practical && condition.zone !== undefined && shot.zone === null
    ? ["nearest_bin", "unverified_estimate"] : [];
  if (isRateId(metricId)) {
    const strict = adoptOutcome(shot);
    const errors: readonly string[] = SHOT_RATE_ERRORS[metricId];
    const outcome = practical ? practicalOutcome(shot, strict) : null;
    return outcome === null
      ? rateSample(strict, errors)
      : { kind: "counted", hit: errors.includes(outcome.result), measurement: null, reference: true, sources: [...outcome.sources, ...zoneSources] };
  }
  const sample = meanSample(metricId, shot);
  return practical && sample.kind === "counted" ? {
    ...sample,
    sources: sample.reference ? [...zoneSources, "estimated_measurement", "unverified_estimate"] : zoneSources,
  } : sample;
}

/** `serve_analysis_sample`: lets and known outsiders are excluded before holding unresolved facts. */
export function serveSample(serve: ServeAnalysisRow, subject: MetricSubject, spec: ServeMetricSpec, practical = false): Sample {
  const player = subjectPlayer(subject);
  if (serve.result === "let") return excludedSample("service_let");
  if (player === null && serve.serverTeam !== null && serve.serverTeam !== subject) return excludedSample("other_service_team");
  if ((serve.serveSide !== null && serve.serveSide !== spec.bins.serve_side) ||
      (serve.pointOutcome !== null && serve.pointOutcome !== spec.bins.point_outcome)) {
    return excludedSample("outside_serve_condition");
  }
  const playerHold = player === null ? null : serve.playerMissingReason;
  if (player !== null && serve.playerId !== null && serve.playerId !== player) return excludedSample("other_player");
  if (playerHold !== null && playerHold !== "server_player_unknown") return unknownSample(playerHold);
  const practicalCourse = practical && spec.id === "serve.course_share";
  const hold = (practicalCourse ? serve.practicalCourse === null ? "practical_serve_landing_unresolved" : null : serve.resultMissingReason)
    ?? serve.serveSideMissingReason ?? serve.pointOutcomeMissingReason ?? playerHold;
  if (hold !== null) return unknownSample(hold);
  if (practicalCourse) {
    return {
      kind: "counted", hit: serve.practicalCourse === spec.bins.serve_course,
      measurement: null, reference: true, sources: serve.practicalCourseSources,
    };
  }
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
  "status" | "estimateKind" | "numerator" | "denominator" | "unknownCount" | "unknownByReason" | "excludedByReason" | "estimatedInputCount" | "strictValue" | "practical"
>;

/**
 * `evaluate_cell` and `metric_value`: a rate with an outcome-dependent exclusion is a
 * range even when nothing was counted; otherwise any counted reference makes a
 * reference value, and only an exact, complete count with nothing unresolved
 * is confirmed.
 */
export function cellOf(
  samples: Sample[], rate: boolean, base: EvidenceBase, practicalSamples: Sample[],
): { value: MetricValue; evidence: MetricEvidence & { practical: PracticalMetricEvidence } } {
  const counted = samples.flatMap((s) => (s.kind === "counted" ? [s] : []));
  const unknownByReason = tally(samples, "unknown");
  const excludedByReason = tally(samples, "excluded");
  const unknownCount = Object.values(unknownByReason).reduce((a, b) => a + b, 0);
  const dependent = Object.entries(excludedByReason).reduce((a, [reason, n]) => a + (OUTCOME_DEPENDENT_EXCLUSIONS.has(reason) ? n : 0), 0);
  const d = counted.length;
  const n = counted.filter((s) => s.hit).length;
  const status = d === 0 ? "unavailable" : unknownCount > 0 ? "partial" : "complete";
  const unresolved = unknownCount + dependent;
  let strictValue: StrictMetricValue;
  let estimateKind: MetricEvidence["estimateKind"];
  if (rate && dependent > 0) {
    estimateKind = "bounds";
    strictValue = { kind: "interval", low: n / (d + dependent), high: (n + dependent) / (d + dependent), reference: null, denominator: d, unresolved };
  } else if (d > 0) {
    estimateKind = counted.some((s) => s.reference) ? "reference" : "exact";
    const v = rate ? n / d : counted.reduce((a, s) => a + (s.measurement ?? 0), 0) / d;
    strictValue =
      estimateKind === "exact" && status === "complete" && unresolved === 0
        ? { kind: "confirmed", value: v, numerator: n, denominator: d }
        : { kind: "reference", value: v, numerator: n, denominator: d, unresolved };
  } else {
    estimateKind = "unavailable";
    const reasons = [...new Set([...Object.keys(unknownByReason), ...Object.keys(excludedByReason)])].sort();
    strictValue = { kind: "unavailable", reason: reasons.length > 0 ? reasons.join(", ") : "no_resolved_observations" };
  }
  const practical = practicalEstimate(practicalSamples, rate);
  let value: MetricValue;
  if (practical.value === null) {
    value = strictValue.kind === "unavailable" ? strictValue : { kind: "unavailable", reason: "no_practical_observations" };
  } else if (
    strictValue.kind === "confirmed" && practical.estimatedCount === 0 && practical.unknownCount === 0
    && strictValue.value === practical.value && d === practical.denominator && n === practical.numerator
  ) {
    value = strictValue;
  } else {
    value = { kind: "reference", value: practical.value, numerator: practical.numerator, denominator: practical.denominator, unresolved: practical.unknownCount };
  }
  return { value, evidence: { ...base, status, estimateKind, numerator: n, denominator: d, unknownCount, unknownByReason, excludedByReason, estimatedInputCount: 0, strictValue, practical } };
}

function practicalEstimate(samples: Sample[], rate: boolean): PracticalMetricEvidence {
  const counted = samples.filter((sample) => sample.kind === "counted");
  const denominator = counted.length;
  const numerator = counted.filter((sample) => sample.hit).length;
  const unknownCount = samples.filter((sample) =>
    sample.kind === "unknown" || (sample.kind === "excluded" && OUTCOME_DEPENDENT_EXCLUSIONS.has(sample.reason)),
  ).length;
  const measurementSum = rate || denominator === 0 ? null : counted.reduce((sum, sample) => sum + (sample.measurement ?? 0), 0);
  const bySource: PracticalMetricEvidence["bySource"] = {};
  for (const sample of counted) {
    for (const source of new Set(sample.sources ?? [])) bySource[source] = (bySource[source] ?? 0) + 1;
  }
  return {
    version: "ledger_practical.v2",
    value: denominator === 0 ? null : (measurementSum ?? numerator) / denominator,
    numerator, denominator, candidateCount: samples.length, unknownCount,
    estimatedCount: counted.filter((sample) => (sample.sources?.length ?? 0) > 0).length,
    bySource,
    measurementSum,
  };
}
