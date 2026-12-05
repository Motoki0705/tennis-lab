/**
 * The demo's copy of main's shot-analysis rules gives the results main gives.
 * `test_demo_analytics_rules.py` runs the same table through main's Python, so
 * the copy follows any change of main's rules.
 */
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

import type { MetricEvidence, MetricValue, ShotAnalysisOutcome } from "../src/lib/contract/types";
import {
  adoptOutcome,
  cellOf,
  meanSample,
  rateSample,
  SHOT_RATE_ERRORS,
  unknownSample,
  type EvidenceBase,
  type OutcomeFacts,
  type ShotRateId,
} from "../src/lib/demo/analytics-rules";

interface CellCase {
  name: string;
  unknown: string[];
  value: MetricValue;
  evidence: Pick<MetricEvidence, "status" | "estimateKind" | "numerator" | "denominator" | "unknownCount" | "unknownByReason" | "excludedByReason">;
}

const TABLE = JSON.parse(readFileSync(new URL("../../tests/demo-analytics-rules.json", import.meta.url), "utf8")) as {
  outcomes: { name: string; facts: OutcomeFacts; outcome: ShotAnalysisOutcome }[];
  rates: (CellCase & { metric: ShotRateId; shots: OutcomeFacts[] })[];
  means: (CellCase & { metric: "shot.mean_contact_height"; measurements: { value: number | null; source: "observed" | "estimated" }[] })[];
};

const BASE: EvidenceBase = {
  snapshotId: "table",
  subjectType: "team",
  subjectId: "A",
  filters: { bins: { zone: "baseline" } },
  binVersion: null,
  candidateCount: 0,
  winnerSource: null,
};

/** The part of a cell the table fixes: the value and the evidence counted from the samples. */
function counted({ value, evidence }: ReturnType<typeof cellOf>) {
  const { status, estimateKind, numerator, denominator, unknownCount, unknownByReason, excludedByReason } = evidence;
  return { value, evidence: { status, estimateKind, numerator, denominator, unknownCount, unknownByReason, excludedByReason } };
}

test("the table covers the rules the demo copies", () => {
  assert.ok(TABLE.outcomes.length >= 10 && TABLE.rates.length >= 5 && TABLE.means.length >= 3);
  const routes = new Set(TABLE.outcomes.flatMap(({ outcome }) => (outcome.source === null ? [] : [outcome.source])));
  assert.deepEqual([...routes].sort(), ["annotated_net_stop", "continued_play", "geometry_line_call_candidate", "reviewed_terminal_cause"]);
  const kinds = new Set([...TABLE.rates, ...TABLE.means].map(({ value }) => value.kind));
  assert.deepEqual([...kinds].sort(), ["confirmed", "interval", "reference", "unavailable"]);
});

for (const { name, facts, outcome } of TABLE.outcomes) {
  test(`outcome: ${name}`, () => {
    assert.deepEqual(adoptOutcome(facts), outcome);
  });
}

for (const { name, metric, shots, unknown, value, evidence } of TABLE.rates) {
  test(`rate cell: ${name}`, () => {
    const samples = [...shots.map((facts) => rateSample(adoptOutcome(facts), SHOT_RATE_ERRORS[metric])), ...unknown.map(unknownSample)];
    assert.deepEqual(counted(cellOf(samples, true, BASE)), { value, evidence });
  });
}

for (const { name, measurements, unknown, value, evidence } of TABLE.means) {
  test(`mean cell: ${name}`, () => {
    const samples = [
      ...measurements.map((m) => meanSample(m.value, "contact_height_missing", m.source !== "observed")),
      ...unknown.map(unknownSample),
    ];
    assert.deepEqual(counted(cellOf(samples, false, BASE)), { value, evidence });
  });
}
