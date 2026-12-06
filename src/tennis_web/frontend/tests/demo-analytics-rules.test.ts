/**
 * The demo's copy of main's shot-analysis rules gives the results main gives.
 * `test_demo_analytics_rules.py` runs the same table through main's Python,
 * from the same entry (the population first), so the copy follows any change
 * of main's rules.
 */
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

import { SHOT_METRIC_UNITS, type ShotConditionParts } from "../src/lib/contract/shot-analysis";
import type { MetricEvidence, MetricValue, PracticalMetricEvidence, ShotAnalysisMetricId, ShotAnalysisOutcome, SideId, StrictMetricValue } from "../src/lib/contract/types";
import {
  adoptOutcome,
  cellOf,
  population,
  shotSample,
  type ContactFacts,
  type EvidenceBase,
  type Sample,
} from "../src/lib/demo/analytics-rules";

type Condition = ShotConditionParts & { side: SideId };

const TABLE = JSON.parse(readFileSync(new URL("../../tests/demo-analytics-rules.json", import.meta.url), "utf8")) as {
  contact: ContactFacts;
  outcomes: { name: string; contact: Partial<ContactFacts>; outcome: ShotAnalysisOutcome }[];
  populations: { name: string; contact: Partial<ContactFacts>; condition: Condition; sample: Exclude<Sample, { kind: "counted" }> | null }[];
  cells: {
    name: string;
    metric: ShotAnalysisMetricId;
    condition: Condition;
    contacts: Partial<ContactFacts>[];
    value: MetricValue;
    strictValue: StrictMetricValue;
    practical: PracticalMetricEvidence;
    evidence: Pick<MetricEvidence, "status" | "estimateKind" | "numerator" | "denominator" | "unknownCount" | "unknownByReason" | "excludedByReason">;
  }[];
};

const contactOf = (overrides: Partial<ContactFacts>): ContactFacts => ({ ...TABLE.contact, ...overrides });

const BASE: EvidenceBase = {
  snapshotId: "table",
  subjectType: "team",
  subjectId: "A",
  filters: {},
  binVersion: null,
  candidateCount: 0,
  winnerSource: null,
};

/** The part of a cell the table fixes: the value and the evidence counted from the samples. */
function counted({ value, evidence }: ReturnType<typeof cellOf>) {
  const { status, estimateKind, numerator, denominator, unknownCount, unknownByReason, excludedByReason, strictValue, practical } = evidence;
  return { value, strictValue, practical, evidence: { status, estimateKind, numerator, denominator, unknownCount, unknownByReason, excludedByReason } };
}

test("the table covers the rules the demo copies", () => {
  const routes = new Set(TABLE.outcomes.flatMap(({ outcome }) => (outcome.source === null ? [] : [outcome.source])));
  assert.deepEqual([...routes].sort(), ["annotated_net_stop", "continued_play", "geometry_line_call_candidate", "reviewed_terminal_cause"]);
  // Every branch of the population: belongs, each exclusion, and each reason to keep a candidate.
  const samples = new Set(TABLE.populations.map(({ sample }) => (sample === null ? "belongs" : `${sample.kind}:${sample.reason}`)));
  for (const branch of [
    "belongs",
    "excluded:serve_attempt",
    "excluded:other_shot_subject",
    "excluded:other_bin",
    "excluded:volley_center",
    "excluded:shot_subtype_unknown",
    "unknown:contact_not_certain",
    "unknown:shot_role_unknown",
    "unknown:contact_zone_boundary_spanned",
    "unknown:shot_team_unknown",
  ]) {
    assert.ok(samples.has(branch), branch);
  }
  const kinds = new Set(TABLE.cells.map(({ value }) => value.kind));
  assert.deepEqual([...kinds].sort(), ["confirmed", "reference", "unavailable"]);
  assert.ok(TABLE.cells.some(({ strictValue }) => strictValue.kind === "interval"));
  // Cells run contacts the population excludes or holds, not only contacts of the condition.
  for (const reason of ["serve_attempt", "other_shot_subject"]) {
    assert.ok(TABLE.cells.some(({ evidence }) => Object.keys(evidence.excludedByReason).includes(reason)), reason);
  }
  assert.ok(TABLE.cells.some(({ evidence }) => Object.keys(evidence.unknownByReason).includes("contact_zone_boundary_spanned")));
});

for (const { name, contact, outcome } of TABLE.outcomes) {
  test(`outcome: ${name}`, () => {
    assert.deepEqual(adoptOutcome(contactOf(contact)), outcome);
  });
}

for (const { name, contact, condition, sample } of TABLE.populations) {
  test(`population: ${name}`, () => {
    const { side, ...parts } = condition;
    assert.deepEqual(population(contactOf(contact), side, parts), sample);
  });
}

for (const { name, metric, condition, contacts, value, strictValue, practical, evidence } of TABLE.cells) {
  test(`cell: ${name}`, () => {
    const { side, ...parts } = condition;
    const samples = contacts.map((c) => shotSample(metric, contactOf(c), side, parts));
    const estimates = contacts.map((c) => shotSample(metric, contactOf(c), side, parts, true));
    assert.deepEqual(
      counted(cellOf(samples, SHOT_METRIC_UNITS[metric] === "ratio", { ...BASE, candidateCount: contacts.length }, estimates)),
      { value, strictValue, practical, evidence },
    );
  });
}
