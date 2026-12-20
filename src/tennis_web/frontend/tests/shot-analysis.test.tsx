import assert from "node:assert/strict";
import test from "node:test";
import { renderToStaticMarkup } from "react-dom/server";

import { EstimateDetails, HoldReasons, SharedEstimateDetails } from "../src/components/metrics/evidence-details";
import { measureDomain, measureDomains, measureFootnote, MeasureStrip } from "../src/components/shots/measure-strip";
import { MissSummary } from "../src/components/shots/miss-summary";
import { ShotCourt } from "../src/components/shots/shot-court";
import { shotPointHref } from "../src/components/shots/shot-list";
import { OutcomeResult } from "../src/components/shots/shot-outcome";
import { filterByResult, unattributedShots, unplacedShots } from "../src/components/shots/shot-screen";
import { TooltipProvider } from "../src/components/ui/tooltip";
import { playerSubject, shotSubject } from "../src/lib/contract/metric-subject";
import {
  ANALYSIS_STROKES,
  checkOutcome,
  CONTACT_ZONES,
  joinShotPages,
  OUTCOME_DEPENDENT_CONFIRMATION,
  OUTCOME_DEPENDENT_EXCLUSIONS,
  rowsUnder,
  checkRowsAgainstCells,
  meanPopulation,
  ratePopulation,
  SHOT_ERRORS,
  shotConditionKey,
  shotConditions,
  shotMetricTable,
  shotOutcomeGroup,
  ZONE_RANGE,
  type ShotCell,
  type ShotCellSet,
  type ShotError,
  type ShotMetricTable,
} from "../src/lib/contract/shot-analysis";
import type {
  MatchDetail,
  MetricCell,
  MetricValue,
  ShotAnalysisOutcome,
  ShotAnalysisRow,
  ShotPage,
} from "../src/lib/contract/types";
import { cellOf, rateSample, unknownSample, type EvidenceBase, type Sample } from "../src/lib/demo/analytics-rules";
import { demoMatches, demoShotPage } from "../src/lib/demo/generate";

const match = demoMatches()[0];
const page = (() => {
  const found = demoShotPage(match.id);
  assert.ok(found);
  return found;
})();

test("condition keys put the stroke before the zone, as the API writes them", () => {
  assert.equal(shotConditionKey({ stroke: "forehand" }), "stroke=forehand");
  assert.equal(shotConditionKey({ zone: "baseline" }), "zone=baseline");
  assert.equal(shotConditionKey({ zone: "baseline", stroke: "forehand" }), "stroke=forehand&zone=baseline");
  assert.throws(() => shotConditionKey({}), /needs a stroke, a zone or both/);
  assert.equal(shotConditions().length, 5 + 5 + 25);
});

test("contact zones keep their court edges: service line and baseline zones reach 1 m to each side", () => {
  const edges = CONTACT_ZONES.slice(1).map((z) => ZONE_RANGE[z].from);
  assert.deepEqual(edges.map((e) => Number(e.toFixed(3))), [5.4, 7.4, 10.885, 12.885]);
  for (let i = 1; i < CONTACT_ZONES.length; i += 1) {
    assert.equal(ZONE_RANGE[CONTACT_ZONES[i - 1]].to, ZONE_RANGE[CONTACT_ZONES[i]].from);
  }
  assert.equal(ZONE_RANGE.behind_baseline.to, Number.POSITIVE_INFINITY);
});

test("the metric table is absent for a generation without shot analysis", () => {
  const withoutShots = {
    players: match.players,
    metricDefinitions: match.metricDefinitions.filter((d) => !d.id.startsWith("shot.")),
    metrics: match.metrics.filter((c) => !c.metricId.startsWith("shot.")),
  };
  assert.equal(shotMetricTable(withoutShots), null);
});

test("the metric table holds every side and condition of the demo", () => {
  const table = shotMetricTable(match);
  assert.ok(table);
  for (const side of ["A", "B"] as const) {
    assert.equal(Object.keys(table[side]).length, shotConditions().length);
  }
  for (const { id } of match.players) {
    const cells: ShotMetricTable["A"] = table[playerSubject(id)];
    assert.equal(Object.keys(cells).length, shotConditions().length);
    assert.equal(cells["stroke=forehand"].speed.evidence.subjectId, id);
    assert.equal(cells["stroke=forehand"].speed.evidence.subjectType, "player");
  }
});

test("a player without a roster side uses the side of each shot on the court", () => {
  const [player] = match.players;
  const sides = match.sides.map((side) => ({ ...side, players: side.players.filter(({ id }) => id !== player.id) }));
  const fromA = shotSubject(sides, match.players, player.id, "A");
  const fromB = shotSubject(sides, match.players, player.id, "B");
  assert.deepEqual(fromA, { player, side: null, subject: playerSubject(player.id) });
  assert.deepEqual(fromB, fromA);

  const base = page.shots.find((row) => row.landing && row.trajectory && row.contact);
  assert.ok(base?.landing && base.trajectory && base.contact);
  const makeRow = (side: "A" | "B" | null, x: number, y: number): ShotAnalysisRow => ({
    ...base, id: `test-shot-${side}`, hitter: { ...base.hitter, side, playerId: player.id },
    practicalPopulation: { side, playerId: player.id, stroke: base.stroke },
    landing: { ...base.landing!, x, y },
    contact: { ...base.contact!, x: x + 1, y: -y },
    trajectory: { ...base.trajectory!, segments: [[[0, x + 1, -y, 1], [1, x, y, 0]]] },
  });
  const rows = [makeRow("A", 2, 7), makeRow("B", 3, -8), makeRow(null, 4, 9)];
  const render = (subject: typeof fromA) => renderToStaticMarkup(<ShotCourt
    shots={rowsUnder(rows, subject.subject, {})} title="テストコート" color="var(--primary)" show={{ trajectory: true, contact: true }}
  />);
  const markup = render(fromA);
  assert.equal(render(fromB), markup);
  assert.match(markup, /cx="2" cy="7"/);
  assert.match(markup, /cx="-3" cy="8"/);
  assert.match(markup, /points="3,-7 2,7"/);
  assert.match(markup, /points="-4,-8 -3,8"/);
  assert.doesNotMatch(markup, /cx="4" cy="9"|points="5,-9 4,9"/);
  assert.match(markup, /打った向きが不明なため、図に表示できない打球が1本/);
});

test("a partial shot analysis fails instead of drawing empty charts", () => {
  const cells = match.metrics;
  const drop = cells.find((c) => c.metricId === "shot.out_wide_rate" && c.condition === "stroke=smash&zone=net_front");
  assert.ok(drop);
  assert.throws(() => shotMetricTable({ ...match, metrics: cells.filter((c) => c !== drop) }), /is missing/);
  assert.throws(() => shotMetricTable({ ...match, metrics: [...cells, drop] }), /Duplicate shot analysis cell/);
  const stray: MetricCell = { ...drop, condition: "stroke=serve_overhead" };
  assert.throws(() => shotMetricTable({ ...match, metrics: [...cells, stray] }), /Unexpected shot analysis cell/);
  const definitions = match.metricDefinitions.filter((d) => d.id !== "shot.mean_speed");
  assert.throws(() => shotMetricTable({ ...match, metricDefinitions: definitions }), /missing the definition shot.mean_speed/);
});

function pages(rows: ShotAnalysisRow[], size: number, overrides: Partial<ShotPage>[] = []): ShotPage[] {
  const out: ShotPage[] = [];
  for (let offset = 0; offset < rows.length; offset += size) {
    out.push({ ...page, shots: rows.slice(offset, offset + size), offset, limit: size, ...overrides[out.length] });
  }
  return out;
}

test("shot pages are joined in order and rejected when they disagree", () => {
  const rows = page.shots;
  const size = Math.ceil(rows.length / 3);
  const ok = pages(rows, size);
  assert.equal(ok.length, 3);
  assert.deepEqual(joinShotPages(ok).shots.map((s) => s.id), rows.map((s) => s.id));

  const changed = ok.map((p, i) => (i === 1 ? { ...p, generation: "other" } : p));
  assert.throws(() => joinShotPages(changed), /changed while they were read/);
  const recounted = ok.map((p, i) => (i === 1 ? { ...p, coverage: { ...p.coverage, volleyCenter: p.coverage.volleyCenter + 1 } } : p));
  assert.throws(() => joinShotPages(recounted), /changed while they were read/);
  assert.throws(() => joinShotPages([ok[0], ok[2]]), /does not follow/);
  assert.throws(() => joinShotPages(ok.slice(0, 2)), new RegExp(`Read ${2 * size} shots of ${rows.length}`));
  // The match-wide coverage the screens show counts the same rows.
  const coverage = { ...page.coverage, byZone: { ...page.coverage.byZone, baseline: page.coverage.byZone.baseline + 1 } };
  assert.throws(() => joinShotPages(ok.map((p) => ({ ...p, coverage }))), /The shot coverage counts \d+ shots in baseline, the rows \d+/);
  const unknown = { ...page.coverage, unknownStroke: page.coverage.unknownStroke + 2, unknownStrokeByReason: { ...page.coverage.unknownStrokeByReason, excluded_by_annotation: 2 } };
  assert.doesNotThrow(() => joinShotPages(ok.map((p) => ({ ...p, coverage: unknown }))), "unknown strokes may include excluded shots");
  const repeated = ok.map((p, i) => (i === 2 ? { ...p, shots: [ok[0].shots[0], ...p.shots.slice(1)] } : p));
  assert.throws(() => joinShotPages(repeated), /repeat a shot/);
  const legacy = ok.map((p) => ({ ...p, zoneVersion: "contact_zone.v1" as const }));
  assert.equal(joinShotPages(legacy).zoneVersion, "contact_zone.v1");
  assert.throws(() => joinShotPages([legacy[0], ...ok.slice(1)]), /changed while they were read/);
  assert.throws(() => joinShotPages([{ ...ok[0], zoneVersion: "contact_zone.v3" as ShotPage["zoneVersion"] }]), /Unsupported contact zone version/);
});

test("practical-only rows keep their page total and the strict coverage", () => {
  const original = page.shots[0];
  const practical: ShotAnalysisRow = {
    ...original, id: "practical-only", stroke: null, zone: null, zoneMissingReason: "unknown",
    strictCandidate: false, practicalZone: null, practicalOutcome: null,
    practicalPopulation: { side: "A", playerId: null, stroke: null },
  };
  const paginated = (extra: ShotAnalysisRow) => pages([...page.shots, extra], 100).map((part) => ({ ...part, total: page.total + 1 }));
  const joined = joinShotPages(paginated(practical));
  assert.equal(joined.shots.length, page.total + 1);
  assert.equal(joined.coverage.analyzedShots, page.total);
  assert.deepEqual(rowsUnder([practical], "A", {}), [practical]);
  const table = shotMetricTable(match);
  assert.ok(table);
  checkRowsAgainstCells(table, joined.shots);
  assert.throws(() => joinShotPages(paginated({ ...practical, practicalPopulation: null })), /needs a practical population/);
});

test("demo rows exclude serves and keep unknown strokes and centre volleys with a zone", () => {
  assert.ok(page.shots.every((s) => s.role !== "serve"));
  assert.ok(page.shots.some((s) => s.stroke === null));
  assert.ok(page.shots.some((s) => s.stroke === "volley_center"));
  const { coverage } = page;
  assert.equal(coverage.unknownStroke, page.shots.filter((s) => s.stroke === null).length);
  assert.equal(
    Object.values(coverage.byStroke).reduce((a, b) => a + b, 0) + coverage.unknownStroke + coverage.volleyCenter,
    coverage.analyzedShots,
  );
  assert.ok(page.shots.some((r) => r.zone !== null && r.contact === null));
  for (const row of page.shots) {
    if (row.zone === null) {
      assert.ok(row.zoneMissingReason, `${row.id} needs a reason for its missing zone`);
      continue;
    }
    if (row.contact === null) {
      // The zone comes from the distance to the net, which stays when the court end of the pair is unresolved.
      assert.equal(row.contactMissingReason, "team_end_unresolved", `${row.id} has a zone without a contact`);
      assert.ok(row.landing === null && row.trajectory === null);
      continue;
    }
    const y = Math.abs(row.contact.y);
    assert.ok(ZONE_RANGE[row.zone].from <= y && y < ZONE_RANGE[row.zone].to, `${row.id} at ${y} m is not in ${row.zone}`);
  }
});

test("demo rows and the point list describe the same shots", () => {
  const shots = new Map(match.points.flatMap((p) => p.shots.map((s) => [s.id, { ...s, pointId: p.id }])));
  for (const row of page.shots) {
    const shot = shots.get(row.id);
    assert.ok(shot);
    assert.equal(row.stroke, shot.stroke);
    assert.equal(row.pointId, shot.pointId);
  }
});

test("demo trajectories are continuous runs that never join across a gap", () => {
  const withTrajectory = page.shots.filter((s) => s.trajectory);
  assert.ok(withTrajectory.length > 0);
  assert.ok(page.shots.some((s) => s.trajectory === null && s.trajectoryMissingReason));
  assert.ok(withTrajectory.some((s) => (s.trajectory?.segments.length ?? 0) > 1));
  for (const row of withTrajectory) {
    for (const segment of row.trajectory?.segments ?? []) {
      assert.ok(segment.length >= 2);
      for (let i = 1; i < segment.length; i += 1) assert.ok(segment[i][0] > segment[i - 1][0]);
    }
  }
});

test("stroke cells leave out unknown strokes and centre volleys; zone cells keep them", () => {
  const table = shotMetricTable(match);
  assert.ok(table);
  // A mean adopts the measured shots of its condition, except those whose contact is not certain.
  const adopts = (cell: ShotCell, rows: ShotAnalysisRow[]) =>
    cell.evidence.practical.denominator === rows.filter((r) => r.speedKmh !== null && r.outcome.holdReason !== "contact_not_certain").length;
  for (const side of ["A", "B"] as const) {
    for (const stroke of ANALYSIS_STROKES) {
      const rows = rowsUnder(page.shots, side, { stroke });
      assert.ok(rows.every((r) => r.stroke === stroke));
      assert.ok(adopts(table[side][`stroke=${stroke}`].speed, rows), `${side} ${stroke}`);
    }
    for (const zone of CONTACT_ZONES) assert.ok(adopts(table[side][`zone=${zone}`].speed, rowsUnder(page.shots, side, { zone })), `${side} ${zone}`);
  }
  // The zone cells hold shots the stroke cells cannot: unknown strokes and centre volleys.
  assert.ok(page.shots.some((s) => s.zone !== null && s.hitter.side !== null && (s.stroke === null || s.stroke === "volley_center")));
});

test("the demo shot cells exercise each scalar display kind", () => {
  const kinds = new Set(match.metrics.filter((c) => c.metricId.startsWith("shot.")).map((c) => c.value.kind));
  assert.deepEqual([...kinds].sort(), ["confirmed", "reference", "unavailable"]);
});

/** A cell whose evidence counts `numerator` of `denominator` shots, with unknown and outcome-dependent ones held. */
function shotCell(value: MetricValue, numerator: number, denominator: number, unknownCount = 0): ShotCell {
  const evidence: ShotCell["evidence"] = {
    snapshotId: "s",
    subjectType: "team",
    subjectId: "t",
    filters: {},
    binVersion: "contact_zone.v1",
    status: denominator === 0 ? "unavailable" : unknownCount > 0 ? "partial" : "complete",
    estimateKind: value.kind === "confirmed" ? "exact" : value.kind,
    numerator,
    denominator,
    candidateCount: denominator + unknownCount,
    unknownCount,
    unknownByReason: unknownCount > 0 ? { immediate_result_unknown: unknownCount } : {},
    excludedByReason: {},
    winnerSource: null, estimatedInputCount: 0,
    strictValue: value,
    practical: {
      version: "practical.v1", value: value.kind === "unavailable" ? null : value.value,
      numerator, denominator, candidateCount: denominator + unknownCount, unknownCount,
      estimatedCount: 0, bySource: {}, measurementSum: value.kind === "unavailable" ? null : value.value * denominator,
    },
  };
  return { value, evidence };
}

const unavailable: MetricValue = { kind: "unavailable", reason: "no_resolved_observations" };
const errorsOf = (cell: ShotCell) => Object.fromEntries(SHOT_ERRORS.map((error) => [error, cell])) as ShotCellSet["errors"];
const BASE: EvidenceBase = { snapshotId: "s", subjectType: "team", subjectId: "t", filters: {}, binVersion: "contact_zone.v1", candidateCount: 0, winnerSource: null };

test("a scalar miss rate keeps counts, estimates and bounds inside the disclosure", () => {
  const legal: ShotAnalysisOutcome = { result: "legal", kind: "reference", source: "continued_play", holdReason: OUTCOME_DEPENDENT_CONFIRMATION };
  const out: ShotAnalysisOutcome = { result: "out_wide", kind: "reference", source: "geometry_line_call_candidate", holdReason: null };
  const missing = unknownSample("shot_team_unknown");
  const counts = (errors: readonly ShotError[]): ShotCell => {
    const practical: Sample[] = [
      { kind: "counted", hit: false, reference: true, measurement: null, sources: ["unverified_estimate"] },
      { kind: "counted", hit: errors.includes("out_wide"), reference: true, measurement: null, sources: ["observed_landing"] },
      missing,
    ];
    return cellOf([rateSample(legal, errors), rateSample(out, errors), missing], true, { ...BASE, candidateCount: 3 }, practical);
  };
  const miss = counts(SHOT_ERRORS);
  const cells: ShotCellSet = {
    miss,
    errors: Object.fromEntries(SHOT_ERRORS.map((error) => [error, counts([error])])) as ShotCellSet["errors"],
    speed: miss,
    height: miss,
  };
  const html = renderToStaticMarkup(<MissSummary cells={cells} color="blue" />);
  const [headline, details] = html.split("<details");
  assert.match(headline, />50%</);
  assert.doesNotMatch(headline, /件|参考値|範囲|ミスの内訳/);
  assert.match(details, /厳格な集計の範囲 50–100%/);
  assert.match(details, /2件から計算（該当 1件）/);
  assert.match(details, /集計保留 1件/);
  assert.match(details, /ミスの内訳/);
  assert.match(details, /推定・自動判定を使った観測 2件/);
  assert.match(details, /10本未満/);
  assert.doesNotMatch(details, /^ open/);
  assert.doesNotMatch(headline, />推定</);
  const filled = { ...miss, evidence: { ...miss.evidence, estimatedInputCount: 1, estimatedInputBreakdown: [
    { rule: "count_annotated_shot", table: "ball_events", reason: "contact_not_certain", count: 1 },
  ] } };
  const marked = renderToStaticMarkup(<MissSummary cells={{ ...cells, miss: filled }} color="blue" />);
  assert.match(marked.split("<details")[0], /aria-label="推定で補った入力 1件"/);
  assert.match(marked, /推定の根拠.*ラケットに当たった可能性のある打球を数えた.*打球・着地の注釈/);
  assert.match(marked, /推定・自動判定を使った観測 2件/);
  assert.doesNotMatch(html, /推定の根拠/);

  const empty = shotCell(unavailable, 0, 0);
  const emptyHtml = renderToStaticMarkup(<MissSummary cells={{ ...cells, miss: empty, errors: errorsOf(empty) }} color="blue" />);
  assert.match(emptyHtml.split("<details")[0], />—</);
  assert.doesNotMatch(emptyHtml, />0%</);
});

test("shared cells show each rule once, with each source and no double counting", () => {
  const inputs = {
    estimatedInputCount: 6,
    estimatedInputBreakdown: [
      { rule: "minimum_rejection_path", table: "ball_events", reason: "point_assignment_unknown", count: 2 },
      { rule: "minimum_rejection_path", table: "match_sequence_transitions", reason: "winner_unknown", count: 3 },
      { rule: "zone_at_annotated_frame", table: "player_position_samples", reason: "timing_window_crosses_zone", count: 1 },
    ],
  };
  const html = renderToStaticMarkup(<SharedEstimateDetails cells={[{ ...inputs, label: "前" }, { ...inputs, label: "後" }]} />);
  const text = html.replace(/<[^>]*>/g, "");
  assert.equal(text.match(/推定で補った入力 6件/g)?.length, 1);
  assert.equal(text.match(/記録の除外が最も少ない試合の流れから補った 5件/g)?.length, 1);
  assert.match(text, /打球・着地の注釈（2件）.*どのポイントの打球か確認できなかった/);
  assert.match(text, /試合系列のスコア推移（3件）.*ポイントの勝敗を確認できなかった/);
  assert.match(text, /注釈時点の選手位置からエリアを決めた 1件.*選手の位置記録/);
  assert.throws(() => renderToStaticMarkup(<EstimateDetails evidence={{ ...inputs, estimatedInputCount: 5 }} />), /Inconsistent/);
});

test("a reviewed out subtype retains the conflict on the result and in the estimate details", () => {
  const rule = "prefer_reviewed_out_subtype";
  const details = renderToStaticMarkup(<EstimateDetails evidence={{
    estimatedInputCount: 1,
    estimatedInputBreakdown: [{ rule, table: "point_outcome_gt_labels", reason: "geometry_conflicts_with_shot_outcome", count: 1 }],
  }} />);
  assert.match(details, /人が確認した種類.*矛盾.*ポイントの終了ラベル.*着地判定と打球結果/);
  const row = renderToStaticMarkup(<OutcomeResult shot={{
    outcome: { result: "out_long", kind: "reference", source: rule, holdReason: null },
    practicalOutcome: { result: "out_long", sources: [] },
  }} />);
  assert.match(row, /人が確認した種類.*バックアウト.*矛盾/);
  assert.doesNotMatch(row, /結果不明|prefer_reviewed/);
});

test("conflicts remain separate from ordinary holds, including combined unavailable reasons", () => {
  const html = renderToStaticMarkup(<HoldReasons
    counts={{ human_review_conflict: 2, winner_unknown: 5, near_line: 3, geometry_line_call_uncertain: 3 }}
    excluded={{ geometry_conflicts_with_shot_outcome: 1 }}
    unavailable="winner_unknown, outcome_gt_serve_conflict, human_review_conflict"
  />);
  assert.match(html, />ポイントの勝敗を確認できなかった</);
  const [conflicts, other] = html.split("</div>").map((section) => section.replace(/<[^>]*>/g, ""));
  assert.match(conflicts, /^矛盾/);
  assert.match(conflicts, /人が確認した結果と他の記録が食い違っていた 2件/);
  assert.match(conflicts, /サーブの確認結果と他の記録が食い違っていた/);
  assert.match(conflicts, /着地判定と打球結果の記録が食い違っていた 1件/);
  assert.doesNotMatch(conflicts, /勝敗を確認できなかった/);
  assert.match(other, /ポイントの勝敗を確認できなかった 5件/);
  assert.match(other, /ライン際でイン・アウトを判定できなかった 6件/);
  assert.doesNotMatch(other, /食い違っていた/);
});

test("a mean says what its dots and its value each count", () => {
  const speeds = [100, 110, null, 120, 90];
  const mean = shotCell({ kind: "reference", value: 105, numerator: 3, denominator: 3, unresolved: 2 }, 3, 3, 2);
  assert.equal(measureFootnote(mean, speeds), "点: 測れた4本／平均: 採用3本・保留 2本");
  const none = shotCell({ kind: "unavailable", reason: "contact_not_certain" }, 0, 0, 2);
  assert.equal(measureFootnote(none, [100, 110]), "点: 測れた2本／平均: 採用0本・保留 2本");
  assert.equal(measureFootnote(shotCell(unavailable, 0, 0, 3), [null, null, null]), "点: 測れた0本／平均: 採用0本・保留 3本");
  assert.equal(measureFootnote(none, []), "この条件の打球は0本（所属未確定 2本）");
  assert.equal(measureFootnote(shotCell(unavailable, 0, 0), []), "この条件の打球はありません");
  const confirmed = shotCell({ kind: "confirmed", value: 105, numerator: 2, denominator: 2 }, 2, 2);
  assert.equal(measureFootnote(confirmed, [100, 110]), "点: 測れた2本／平均: 採用2本");
  // A mean adopts only shots of its condition, and holds every row it did not adopt.
  assert.throws(() => meanPopulation(mean, [100, null]), /adopts 3 of 2 rows and holds 2 shots/);
  assert.throws(() => meanPopulation(mean, [...speeds, 95]), /adopts 3 of 6 rows and holds 2 shots/);
  assert.deepEqual(meanPopulation(shotCell({ ...mean.value, unresolved: 5 } as MetricValue, 3, 3, 5), speeds), {
    plotted: 4,
    adopted: 3,
    held: 2,
    uncertain: 3,
  });
});

test("a mean may adopt shots the court cannot place, and the strip says so (#3614 round 2)", () => {
  // Ten heights adopted; one row has no court coordinates (its court end is unresolved), so nine can be drawn.
  const heights = [1.1, 1.2, 0.9, 1.0, 1.3, 0.8, 1.05, 1.15, 0.95, null];
  const adopted = shotCell({ kind: "confirmed", value: 1.062, numerator: 10, denominator: 10 }, 10, 10);
  assert.deepEqual(meanPopulation(adopted, heights), { plotted: 9, adopted: 10, held: 0, uncertain: 0 });
  assert.equal(measureFootnote(adopted, heights, 1), "点: 図に出せる9本（座標を出せない打球 1本）／平均: 採用10本");

  // The demo has such shots; every screen check passes on them and the stored means keep them.
  let unplacedAdopted = 0;
  for (const m of demoMatches()) {
    const rows = demoShotPage(m.id)?.shots ?? [];
    const table = shotMetricTable(m);
    assert.ok(table);
    assert.doesNotThrow(() => checkRowsAgainstCells(table, rows), m.id);
    for (const side of ["A", "B"] as const) {
      for (const condition of shotConditions()) {
        const under = rowsUnder(rows, side, condition);
        const { plotted, adopted: n } = meanPopulation(table[side][shotConditionKey(condition)].height, under.map((r) => r.contact?.heightM ?? null));
        if (n > plotted) unplacedAdopted += 1;
      }
    }
  }
  assert.ok(unplacedAdopted > 0);
  assert.ok(unplacedShots(page.shots) > 0);
});

test("a range counts its ranged shots from the rows, and stops when the cell excludes others (#3614 round 3, demo-001-p17-s4)", () => {
  const table = shotMetricTable(match);
  assert.ok(table);
  const row = page.shots.find((r) => r.id === "demo-001-p17-s4");
  assert.ok(row && row.hitter.side === "A" && row.stroke === "forehand");
  assert.equal(row.outcome.holdReason, "geometry_landing_outcome_dependent_missing");
  // Unchanged, the counts of every rate come from the rows and match the cell.
  const forehands = rowsUnder(page.shots, "A", { stroke: "forehand" });
  const cell = table.A["stroke=forehand"].miss;
  const population = ratePopulation(cell, forehands);
  assert.equal(population.ranged, forehands.filter((r) => OUTCOME_DEPENDENT_EXCLUSIONS.has(r.outcome.holdReason ?? "")).length);
  assert.equal(population.ranged + population.held + population.counted, forehands.length);
  assert.equal(population.ranged, Object.entries(cell.evidence.excludedByReason).reduce((a, [k, n]) => a + (OUTCOME_DEPENDENT_EXCLUSIONS.has(k) ? n : 0), 0));
  // The same row held as an uncertain line call instead: the counted rows still agree, the ranged ones do not.
  const changed = page.shots.map((r) => (r === row ? { ...r, outcome: { ...r.outcome, holdReason: "geometry_line_call_uncertain" } } : r));
  assert.throws(
    () => checkRowsAgainstCells(table, changed),
    /Shot rows disagree with the miss rate of side A under stroke=forehand: \d+ rows and \d+ cell exclusions held as geometry_landing_outcome_dependent_missing/,
  );
  // A held row of a reason the cell does not hold stops the screen too.
  const held = { ...forehands[0], id: "extra", outcome: { result: null, kind: "unavailable" as const, source: null, holdReason: "some_other_hold" } };
  assert.throws(() => ratePopulation(cell, [...forehands, held]), /1 rows held as some_other_hold, the cell holds 0 as unknown/);
});

test("a mean adopts no speed the rows lack", () => {
  const table = shotMetricTable(match);
  assert.ok(table);
  const without = page.shots.map((r) => (r.hitter.side === "A" && r.stroke === "forehand" && r.speedKmh !== null ? { ...r, speedKmh: null } : r));
  assert.throws(() => checkRowsAgainstCells(table, without), /The mean speed of side A under stroke=forehand adopts \d+ speeds of 0 rows with one/);
});

/** Every `left: N%` of a rendered strip. */
const positions = (html: string) => [...html.matchAll(/left:([-\d.]+)%/g)].map((m) => Number(m[1]));

test("a stored mean beyond the drawable heights stays on the shared axis (#3614 round 3)", () => {
  // One height can be drawn (0.8 m); the other row has no court coordinates, but the stored mean adopted its 1.8 m.
  const rows = [
    { ...page.shots[0], id: "drawn", contact: { x: 0, y: -11, heightM: 0.8 } },
    { ...page.shots[0], id: "unplaced", contact: null, landing: null, trajectory: null },
  ];
  const mean = shotCell({ kind: "confirmed", value: 1.3, numerator: 2, denominator: 2 }, 2, 2);
  const cells: ShotCellSet = { miss: mean, errors: errorsOf(mean), speed: mean, height: mean };
  const heights = rows.map((r) => r.contact?.heightM ?? null);
  const strip = (domain: ReturnType<typeof measureDomain>) =>
    renderToStaticMarkup(
      <TooltipProvider>
        <MeasureStrip label="打点の高さ" unit="m" cell={mean} samples={heights} unplaced={1} domain={domain} color="blue" />
      </TooltipProvider>,
    );
  // An axis from the rows alone ends at 1 m: the mean would be drawn at 130%, so the strip refuses it.
  assert.deepEqual(measureDomain(heights, 0.5, 0), { min: 0, max: 1 });
  assert.throws(() => strip(measureDomain(heights, 0.5, 0)), /打点の高さ 1.3 is off the axis/);
  // The screens' axis holds the stored mean.
  const domain = measureDomains(rows, [cells]).height;
  assert.deepEqual(domain, { min: 0, max: 1.5 });
  const drawn = positions(strip(domain));
  assert.equal(drawn.length, 2);
  for (const left of drawn) assert.ok(left >= 0 && left <= 100, `${left}%`);

  // On both demo screens, every strip of every condition with more heights adopted than drawn stays on its axis.
  let checked = 0;
  for (const m of demoMatches()) {
    const shots = demoShotPage(m.id)?.shots ?? [];
    const table = shotMetricTable(m);
    assert.ok(table);
    const screens = [
      { parts: ANALYSIS_STROKES.map((stroke) => ({ stroke })) },
      { parts: CONTACT_ZONES.map((zone) => ({ zone })) },
    ];
    for (const { parts } of screens) {
      const domains = measureDomains(shots, (["A", "B"] as const).flatMap((side) => parts.map((p) => table[side][shotConditionKey(p)])));
      for (const side of ["A", "B"] as const) {
        for (const p of parts) {
          const set = table[side][shotConditionKey(p)];
          const under = rowsUnder(shots, side, p);
          const values = under.map((r) => r.contact?.heightM ?? null);
          if (set.height.evidence.denominator <= values.filter((v) => v !== null).length) continue;
          checked += 1;
          const html = renderToStaticMarkup(
            <TooltipProvider>
              <MeasureStrip label="打点の高さ" unit="m" cell={set.height} samples={values} domain={domains.height} color="blue" />
              <MeasureStrip label="球速" unit="kmh" cell={set.speed} samples={under.map((r) => r.speedKmh)} domain={domains.speed} color="blue" />
            </TooltipProvider>,
          );
          for (const left of positions(html)) assert.ok(left >= 0 && left <= 100, `${m.id} ${side} ${shotConditionKey(p)} ${left}%`);
        }
      }
    }
  }
  assert.ok(checked > 0);
});

test("the result filter groups shots as the miss rate counts them", () => {
  const rows = page.shots;
  const groups = ["miss", "legal", "unresolved"] as const;
  assert.equal(groups.reduce((n, g) => n + filterByResult(rows, g).length, 0), rows.length);
  // The practical filter adopts a known one-sided result when a result is available.
  const held = rows.filter((r) => r.outcome.holdReason === OUTCOME_DEPENDENT_CONFIRMATION);
  assert.ok(held.length > 0 && held.every((r) => r.outcome.result !== null));
  assert.ok(held.every((r) => filterByResult([r], "unresolved").length === 0));

  // The filter counts are the rate's population, cell by cell, whatever the kind of the value.
  const table = shotMetricTable(match);
  assert.ok(table);
  for (const side of ["A", "B"] as const) {
    for (const condition of shotConditions()) {
      const selected = rowsUnder(rows, side, condition);
      const cell: ShotCell = table[side][shotConditionKey(condition)].miss;
      const { value, evidence } = cell;
      const unresolved = filterByResult(selected, "unresolved").length;
      assert.equal(evidence.practical.denominator, selected.length - unresolved);
      assert.equal(evidence.practical.numerator, filterByResult(selected, "miss").length);
      // Held shots include those that might belong to the condition, so there are at least as many as the rows show.
      if (value.kind === "reference") assert.ok(value.unresolved >= unresolved);
    }
  }
  assert.doesNotThrow(() => checkRowsAgainstCells(table, rows));
});

test("the screen selects the practical shot population reported by the API", () => {
  const base = page.shots.find((row) => row.hitter.side === "B" && row.stroke === "forehand");
  assert.ok(base);
  const attributed: ShotAnalysisRow = {
    ...base, id: "practical", practicalZone: "baseline",
    practicalPopulation: { side: "A", playerId: "practical-player", stroke: "backhand" },
  };
  const held: ShotAnalysisRow = { ...base, id: "held", practicalPopulation: null };
  const old: ShotAnalysisRow = { ...base, id: "old", practicalPopulation: undefined, practicalZoneSources: undefined };
  const rows = [attributed, held, old];
  assert.deepEqual(rowsUnder(rows, "A", { stroke: "backhand", zone: "baseline" }), [attributed]);
  assert.deepEqual(rowsUnder(rows, playerSubject("practical-player"), {}), [attributed]);
  assert.deepEqual(rowsUnder(rows, "B", { stroke: "forehand" }), [old]);
  assert.equal(unattributedShots(rows), 1);
});

/** The demo cells with one cell replaced. */
function withCell(cell: MetricCell, replacement: MetricCell): Pick<MatchDetail, "metricDefinitions" | "metrics" | "players"> {
  return { ...match, metrics: match.metrics.map((c) => (c === cell ? replacement : c)) };
}

const RATE_IDS = [
  ["shot.miss_rate", "miss"],
  ["shot.net_error_rate", "net_error"],
  ["shot.out_long_rate", "out_long"],
  ["shot.out_wide_rate", "out_wide"],
  ["shot.out_both_rate", "out_both"],
] as const;

test("a range whose numerator disagrees with the rows stops the screen, even when its denominator agrees", () => {
  for (const [metricId, rate] of RATE_IDS) {
    // A range with counted shots: the evidence keeps its numerator although the value does not show it.
    const cell = match.metrics.find((c) => c.metricId === metricId && c.evidence?.strictValue.kind === "interval" && c.evidence.denominator > 0);
    assert.ok(cell && cell.evidence?.strictValue.kind === "interval", metricId);
    const { numerator: n, denominator: d, strictValue } = cell.evidence;
    const k = strictValue.unresolved - cell.evidence.unknownCount;
    // Shift the numerator by one and keep the range consistent with it, so only the rows can tell.
    const shifted = n < d ? n + 1 : n - 1;
    const replacement: MetricCell = {
      ...cell,
      evidence: { ...cell.evidence, numerator: shifted, strictValue: { ...strictValue, low: shifted / (d + k), high: (shifted + k) / (d + k) } },
    };
    const table = shotMetricTable(withCell(cell, replacement));
    assert.ok(table);
    assert.throws(
      () => checkRowsAgainstCells(table, page.shots),
      new RegExp(`Shot rows disagree with the ${rate} rate of side ${cell.side} under ${cell.condition?.replace(/[?&]/g, "\\$&")}`),
    );
  }
});

test("strict bounds and practical scalars must agree with their own evidence", () => {
  const cell = match.metrics.find((c) => c.metricId === "shot.miss_rate" && c.evidence?.strictValue.kind === "interval" && c.value.kind === "reference");
  assert.ok(cell?.evidence && cell.value.kind === "reference");
  const { evidence, value } = cell;
  assert.throws(
    () => shotMetricTable(withCell(cell, { ...cell, evidence: { ...evidence, numerator: evidence.numerator + 1 } })),
    /has a value that its evidence does not support/,
  );
  assert.throws(
    () => shotMetricTable(withCell(cell, { ...cell, value: { ...value, unresolved: value.unresolved + 1 } })),
    /disagrees with its practical estimate/,
  );
  assert.throws(() => shotMetricTable(withCell(cell, { ...cell, evidence: null })), /has no practical evidence/);
});

test("rows that disagree with the rates stop the screen instead of contradicting it", () => {
  const table = shotMetricTable(match);
  assert.ok(table);
  const counted = page.shots.findIndex((r) => r.hitter.side !== null && shotOutcomeGroup(r.outcome) === "legal");
  assert.ok(counted >= 0);
  const flipped = page.shots.map((r, i) => (i === counted ? { ...r, outcome: { ...r.outcome, result: "net_error" as const } } : r));
  assert.throws(() => checkRowsAgainstCells(table, flipped), /Shot rows disagree with the (miss|net_error) rate/);
  const changedPractical = page.shots.map((r, i) => i === counted && r.practicalOutcome ? {
    ...r, practicalOutcome: { ...r.practicalOutcome, result: "net_error" as const },
  } : r);
  assert.throws(() => checkRowsAgainstCells(table, changedPractical), /Shot rows disagree with the practical (miss|net_error) rate/);
  const dropped = page.shots.filter((_, i) => i !== counted);
  assert.throws(() => checkRowsAgainstCells(table, dropped), /Shot rows disagree/);
});

test("the five rates of a condition must count the same shots", () => {
  // A reference net error rate that holds one more unknown shot than its miss rate, consistent in itself.
  const cell = match.metrics.find((c) => c.metricId === "shot.net_error_rate" && c.evidence?.strictValue.kind === "reference");
  assert.ok(cell?.evidence?.strictValue.kind === "reference");
  const { evidence } = cell;
  const replacement: MetricCell = {
    ...cell,
    evidence: {
      ...evidence,
      status: "partial",
      strictValue: { ...cell.evidence.strictValue, unresolved: cell.evidence.strictValue.unresolved + 1 },
      unknownCount: evidence.unknownCount + 1,
      unknownByReason: { ...evidence.unknownByReason, shot_team_unknown: (evidence.unknownByReason.shot_team_unknown ?? 0) + 1 },
    },
  };
  const table = shotMetricTable(withCell(cell, replacement));
  assert.ok(table);
  assert.throws(
    () => checkRowsAgainstCells(table, page.shots),
    new RegExp(`The net_error rate of side ${cell.side} under ${cell.condition?.replace(/[?&]/g, "\\$&")} counts other shots than its miss rate`),
  );
});

test("an unavailable rate keeps the shots that might belong (demo-001, A forehand at the net)", () => {
  const table = shotMetricTable(match);
  assert.ok(table);
  const condition = { stroke: "forehand", zone: "net_front" } as const;
  const cell = table.A[shotConditionKey(condition)].miss;
  const under = rowsUnder(page.shots, "A", condition);
  assert.equal(cell.value.kind, "unavailable");
  assert.equal(under.length, 0);
  assert.deepEqual(ratePopulation(cell, under), { counted: 0, errors: 0, ranged: 0, held: 0, uncertain: 7 });
});

test("a continued rally keeps its result and the estimate retains the confirmation path", () => {
  const row = page.shots.find((r) => r.id === "demo-001-p7-s2");
  assert.equal(row?.landing?.source, "estimated");
  assert.deepEqual(row.outcome, { result: "legal", kind: "reference", source: "continued_play", holdReason: OUTCOME_DEPENDENT_CONFIRMATION });
  assert.equal(shotOutcomeGroup(row.outcome), "unresolved");
  assert.deepEqual(row.practicalOutcome, { result: "legal", sources: ["unverified_estimate"] });
  for (const m of demoMatches()) {
    for (const r of demoShotPage(m.id)?.shots ?? []) {
      if (r.outcome.source !== "geometry_line_call_candidate") continue;
      // A row whose court end is unresolved hides its landing, observed or not.
      if (r.landing === null) assert.equal(r.landingMissingReason, "team_end_unresolved", r.id);
      else assert.equal(r.landing.source, "observed", r.id);
    }
  }
});

test("the demo recovers rates that depended entirely on held results", () => {
  const recovered = demoMatches().flatMap((m) => m.metrics).filter((cell) =>
    cell.metricId === "shot.miss_rate" && cell.evidence?.strictValue.kind === "interval"
    && cell.evidence.denominator === 0 && cell.value.kind === "reference",
  );
  assert.ok(recovered.length > 0);
  assert.ok(recovered.every((cell) => (cell.evidence?.practical?.estimatedCount ?? 0) > 0));
});

test("outcomes that break the contract are rejected when the pages are read", () => {
  const row = page.shots[0];
  const bad: ShotAnalysisOutcome[] = [
    { result: null, kind: "reference", source: null, holdReason: "immediate_result_unknown" },
    { result: null, kind: "unavailable", source: null, holdReason: null },
    { result: "legal", kind: "unavailable", source: null, holdReason: null },
    { result: "out_long", kind: "reference", source: null, holdReason: null },
    { result: "legal", kind: "confirmed", source: "reviewed_terminal_cause", holdReason: "immediate_result_unknown" },
  ];
  for (const outcome of bad) {
    assert.throws(() => checkOutcome({ id: row.id, outcome }), /inconsistent outcome/);
    assert.throws(() => joinShotPages([{ ...page, shots: [{ ...row, outcome }], total: 1 }]), /inconsistent outcome/);
  }
  const held: ShotAnalysisOutcome = { result: "legal", kind: "reference", source: "continued_play", holdReason: OUTCOME_DEPENDENT_CONFIRMATION };
  assert.doesNotThrow(() => checkOutcome({ id: row.id, outcome: held }));
  assert.equal(shotOutcomeGroup(held), "unresolved");
  assert.equal(shotOutcomeGroup({ ...held, holdReason: null }), "legal");
});

test("shots without a hitting pair count for neither pair, and both pairs hold them", () => {
  const rows = page.shots;
  const unattributed = rows.filter((r) => r.hitter.side === null);
  assert.equal(unattributedShots(rows), unattributed.length);
  assert.ok(unattributed.length > 0);
  for (const side of ["A", "B"] as const) assert.ok(rowsUnder(rows, side, {}).every((r) => r.hitter.side === side));
  const table = shotMetricTable(match);
  assert.ok(table);
  // Either pair might have hit it, so each pair's cell holds it in `unresolved`.
  assert.ok(unattributed.some((r) => r.stroke === "forehand"));
  for (const side of ["A", "B"] as const) {
    const miss: MetricValue = table[side]["stroke=forehand"].miss.value;
    assert.ok(miss.kind === "reference", `${side} forehand is ${miss.kind}`);
    const own = rowsUnder(rows, side, { stroke: "forehand" }).filter((r) => r.practicalOutcome === null).length;
    assert.equal(miss.unresolved, own + unattributed.filter((r) => r.stroke === "forehand").length);
  }
});

test("a practical shot result keeps its source in the tooltip", () => {
  const outcome: ShotAnalysisOutcome = { result: null, kind: "unavailable", source: null, holdReason: "geometry_landing_outcome_dependent_missing" };
  const shot: Pick<ShotAnalysisRow, "outcome" | "practicalOutcome"> = {
    outcome,
    practicalOutcome: { result: "out_wide", sources: ["estimated_landing"] },
  };
  const rendered = renderToStaticMarkup(<OutcomeResult shot={shot} />);
  assert.match(rendered, /title="推定した着地点から判定"/);
  assert.match(rendered, />サイドアウト</);
  const unavailable = renderToStaticMarkup(<OutcomeResult shot={{ ...shot, practicalOutcome: null }} />);
  assert.match(unavailable, /title="着地点が見えていない"/);
  assert.match(unavailable, />結果不明</);
});

test("a shot links to its point with the shot selected, and an unlinked shot has no link", () => {
  assert.equal(shotPointHref("m-1", { id: "s-9", pointId: "p 3" }), "/matches/m-1/points?point=p+3&shot=s-9");
  assert.equal(shotPointHref("m-1", { id: "s-9", pointId: null }), null);
});

test("the demo match keeps the shot analysis out of the side comparison", () => {
  const detail: MatchDetail = match;
  assert.ok(detail.metrics.filter((c) => c.metricId.startsWith("shot.")).every((c) => c.condition !== null));
});

test("a home-court bounce counts as a miss without adding a net or out error", () => {
  const base = page.shots.find((shot) => shot.hitter.side === "A" && shot.zone !== null);
  assert.ok(base);
  const row: ShotAnalysisRow = {
    ...base,
    outcome: { result: "other", kind: "reference", source: "estimated_shot_failure", holdReason: null },
    practicalOutcome: { result: "other", sources: [] },
  };
  const joined = joinShotPages([{ ...page, shots: page.shots.map((shot) => shot === base ? row : shot) }]);
  assert.equal(shotOutcomeGroup(joined.shots[page.shots.indexOf(base)].outcome), "miss");
  assert.match(renderToStaticMarkup(<OutcomeResult shot={row} />), /その他/);

  const empty = shotCell(unavailable, 0, 0);
  const missing = shotCell(unavailable, 0, 0, 1);
  const miss = shotCell({ kind: "confirmed", value: 1, numerator: 1, denominator: 1 }, 1, 1);
  const zero = shotCell({ kind: "confirmed", value: 0, numerator: 0, denominator: 1 }, 0, 1);
  const cells = Object.fromEntries(shotConditions().map((condition) => {
    const key = shotConditionKey(condition);
    return [key, rowsUnder([row], "A", condition).length > 0
      ? { miss, errors: errorsOf(zero), height: missing, speed: missing }
      : { miss: empty, errors: errorsOf(empty), height: empty, speed: empty }];
  }));
  checkRowsAgainstCells({ A: cells } as ShotMetricTable, [row]);
});
