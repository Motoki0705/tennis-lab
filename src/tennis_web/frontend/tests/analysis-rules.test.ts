/**
 * The classification and aggregation rules of フォームの違い, 配置と打球,
 * 重要ポイント・ラリーの長さ and 今日の3つ, on hand-made shot poses, positions,
 * shots and score sequences.
 */
import assert from "node:assert/strict";
import test from "node:test";

import {
  arrangementAt, courseOf, formationAnalysis, formationKeyText, hitterFrame, isFront, lateralOf, pairFormation,
  PAIR_FORMATIONS, LATERALS, type FormationAnalysis, type FormationGroup,
} from "../src/lib/analysis/formation";
import { defaultFormStroke, formAnalysis, formReading, formScale, type FormFeature, type FormMarks } from "../src/lib/analysis/form";
import { playerInsights, type InsightInput } from "../src/lib/analysis/insights";
import { buildAnalysisPage } from "../src/lib/analysis/page-model";
import { ownErrors } from "../src/lib/analysis/point-finish";
import { isImportantScore, pointImportance, pressure, rallyBucket, RALLY_BUCKETS, type Pressure } from "../src/lib/analysis/pressure";
import { shotMetricTable } from "../src/lib/contract/shot-analysis";
import { shotPoseGroups, type ShotPoseMissKind, type ShotPoseRow } from "../src/lib/contract/shot-pose";
import type { Game, PlayerPosition, Point, ShotAnalysisRow, SideId } from "../src/lib/contract/types";
import { demoMatches, demoPositionPage, demoServeAnalysis, demoShotPage } from "../src/lib/demo/generate";
import { demoShotPosePage } from "../src/lib/demo/shot-poses";

const matches = demoMatches();
const match = matches[0];
const shotTemplate = demoShotPage(match.id)!.shots.find((row) => row.role !== "serve" && row.landing !== null)!;
const positionTemplate = demoPositionPage(match.id, 0, 100_000)!.positions.find((row) => row.phase === "shot_contact" && row.position !== null)!;

// The four players of the hand-made rallies: A1 and A2 against B1 and B2.
const SIDE_OF: Record<string, SideId> = { A1: "A", A2: "A", B1: "B", B2: "B" };

type Spot = { x: number; y: number } | null;

function positionsAt(shotId: string, spots: Record<string, Spot>): PlayerPosition[] {
  return Object.entries(spots).map(([playerId, position], slot) => ({
    ...positionTemplate,
    id: `${shotId}-${playerId}`, phase: "shot_contact", shotId, slot, playerId, side: SIDE_OF[playerId],
    position, missingReason: position === null ? "player_not_observed" : null,
  }));
}

type Result = "legal" | "net_error" | "out_long";

function shotRow(id: string, hitter: string, result: Result | null, landing: { x: number; y: number } | null, role: ShotAnalysisRow["role"] = "rally"): ShotAnalysisRow {
  return {
    ...shotTemplate,
    id, pointId: `p-${id}`, role,
    practicalPopulation: { playerId: hitter, side: SIDE_OF[hitter], stroke: "forehand" },
    practicalOutcome: result === null ? null : { result, sources: [] },
    landing: landing === null ? null : {
      ...shotTemplate.landing!, ...landing, source: "observed", practicalSources: [],
      practicalCall: result === "out_long" ? "out" : "in",
    },
  };
}

// ---- The hitter frame and the classes --------------------------------------

test("the hitter frame puts the hitter's pair at negative Y and the hitter at X ≥ 0, the same for every point", () => {
  // Pair A already plays at negative Y; a hitter at X < 0 is mirrored.
  const a = hitterFrame("A", { x: -2, y: -11 });
  assert.deepEqual(a({ x: -2, y: -11 }), { x: 2, y: -11 });
  assert.deepEqual(a({ x: 3, y: 2 }), { x: -3, y: 2 });
  // Pair B plays at positive Y: flipped in Y; a hitter at X ≥ 0 keeps its X.
  const b = hitterFrame("B", { x: 1, y: 10 });
  assert.deepEqual(b({ x: 1, y: 10 }), { x: 1, y: -10 });
  assert.deepEqual(b({ x: -4, y: -3 }), { x: -4, y: 3 });
  // A hitter exactly on the centre line is not mirrored.
  assert.deepEqual(hitterFrame("A", { x: 0, y: -9 })({ x: 2, y: 5 }), { x: 2, y: 5 });
});

test("前 is inside the service line, and a pair is 2人とも前, 雁行陣 or 2人とも後ろ by its players at 前", () => {
  assert.equal(isFront({ x: 0, y: -6.39 }), true);
  assert.equal(isFront({ x: 0, y: -6.4 }), false);
  assert.equal(isFront({ x: 0, y: 6.39 }), true);
  assert.equal(pairFormation([{ x: 1, y: -3 }, { x: -1, y: -5 }]), "both_front");
  assert.equal(pairFormation([{ x: 1, y: -3 }, { x: -1, y: -11 }]), "staggered");
  assert.equal(pairFormation([{ x: 1, y: -9 }, { x: -1, y: -11 }]), "both_back");
  assert.deepEqual([lateralOf(1.84), lateralOf(1.83), lateralOf(0), lateralOf(-1.83), lateralOf(-1.84)], ["straight", "center", "center", "center", "cross"]);
});

test("the arrangement needs all four players with a position, a side and two per side; the opponents' front player is split only in 雁行陣", () => {
  const spots = { A1: { x: 2, y: -11 }, A2: { x: -2.5, y: -3 }, B1: { x: 2.5, y: 3 }, B2: { x: -2, y: 11 } };
  const found = arrangementAt(positionsAt("s", spots), "A1")!;
  assert.deepEqual(found.key, { own: "staggered", opponent: "staggered", opponentFront: "straight" });
  assert.equal(found.side, "A");
  // The opponents' front player comes first.
  assert.deepEqual(found.arrangement.opponents, [{ x: 2.5, y: 3 }, { x: -2, y: 11 }]);
  // Seen from B1 at X = 2.5 on pair B's end, the same court flips in Y.
  const fromB = arrangementAt(positionsAt("s", spots), "B1")!;
  assert.deepEqual(fromB.arrangement.hitter, { x: 2.5, y: -3 });
  assert.deepEqual(fromB.key, { own: "staggered", opponent: "staggered", opponentFront: "cross" });
  // Mirrored: the hitter at X < 0 makes the opponent at X = −2.5 the straight side.
  const mirrored = arrangementAt(positionsAt("s", { ...spots, A1: { x: -2, y: -11 }, B1: { x: -2.5, y: 3 } }), "A1")!;
  assert.equal(mirrored.key.opponentFront, "straight");
  assert.deepEqual(arrangementAt(positionsAt("s", { ...spots, B2: { x: 0, y: 4 } }), "A1")!.key, { own: "staggered", opponent: "both_front", opponentFront: null });

  assert.equal(arrangementAt(positionsAt("s", { ...spots, B2: null }), "A1"), null);
  assert.equal(arrangementAt(positionsAt("s", { A1: spots.A1, A2: spots.A2, B1: spots.B1 }), "A1"), null);
  assert.equal(arrangementAt(positionsAt("s", spots).map((row) => (row.playerId === "B2" ? { ...row, side: null } : row)), "A1"), null);
  assert.equal(arrangementAt(positionsAt("s", spots).map((row) => (row.playerId === "B2" ? { ...row, side: "A" as const } : row)), "A1"), null);
  assert.equal(arrangementAt(positionsAt("s", spots).map((row) => (row.playerId === "B2" ? { ...row, playerId: "B1" } : row)), "A1"), null);
  assert.equal(arrangementAt(positionsAt("s", spots), "C9"), null);
});

test("a course is ネット for a net error, unknown without a landing, else its lateral class, depth and out call in the hitter frame", () => {
  const frame = hitterFrame("B", { x: -2, y: 10 });
  // Pair B hits towards negative Y; the frame flips Y and mirrors X.
  assert.deepEqual(courseOf(shotRow("c", "B1", "legal", { x: 3, y: -9 }), frame), { kind: "landed", lateral: "cross", deep: true, out: false });
  assert.deepEqual(courseOf(shotRow("c", "B1", "legal", { x: -2, y: -6.4 }), frame), { kind: "landed", lateral: "straight", deep: false, out: false });
  assert.deepEqual(courseOf(shotRow("c", "B1", "out_long", { x: 0, y: -12.5 }), frame), { kind: "landed", lateral: "center", deep: true, out: true });
  assert.deepEqual(courseOf(shotRow("c", "B1", "net_error", { x: 0, y: -1 }), frame), { kind: "net" });
  assert.deepEqual(courseOf(shotRow("c", "B1", "legal", null), frame), { kind: "unknown" });
});

// ---- Aggregation -----------------------------------------------------------

/** A1 at the baseline, A2 at the net, and the opponents in 雁行陣 with the front player at `frontX`. */
const staggered = (frontX: number) => ({ A1: { x: 2, y: -11 }, A2: { x: -1, y: -3 }, B1: { x: frontX, y: 3 }, B2: { x: -frontX, y: 11 } });

function rally(shots: { id: string; result: Result | null; landing: { x: number; y: number } | null; spots: Record<string, Spot> | null }[]) {
  return {
    rows: shots.map(({ id, result, landing }) => shotRow(id, "A1", result, landing)),
    positions: shots.flatMap(({ id, spots }) => (spots === null ? [] : positionsAt(id, spots))),
  };
}

test("shots group by arrangement, most first, with misses, courses, median positions and the unknown arrangements counted apart", () => {
  const { rows, positions } = rally([
    { id: "1", result: "legal", landing: { x: -3, y: 9 }, spots: staggered(3) },
    { id: "2", result: "net_error", landing: null, spots: staggered(2.5) },
    { id: "3", result: "legal", landing: null, spots: staggered(2) },
    { id: "4", result: null, landing: { x: 3, y: 5 }, spots: staggered(3) },
    { id: "5", result: "legal", landing: { x: 0, y: 8 }, spots: staggered(0) },
    { id: "6", result: "legal", landing: { x: 0, y: 8 }, spots: null },
    { id: "7", result: "legal", landing: { x: 0, y: 8 }, spots: { ...staggered(3), A2: null } },
  ]);
  const serve = shotRow("8", "A1", "legal", { x: 1, y: 4 }, "serve");
  const partner = shotRow("9", "A2", "legal", { x: 1, y: 4 });
  const result = formationAnalysis([...rows, serve, partner], [...positions, ...positionsAt("8", staggered(3)), ...positionsAt("9", staggered(3))], "A1");
  assert.equal(result.unknownArrangement, 2);
  assert.deepEqual(result.groups.map(({ key }) => formationKeyText(key)), ["staggered|staggered|straight", "staggered|staggered|center"]);
  const [straight, center] = result.groups;
  assert.deepEqual(straight.shots.map(({ shotId }) => shotId), ["1", "2", "3", "4"]);
  assert.deepEqual(straight.miss, { n: 3, m: 1 });
  assert.deepEqual([straight.courses, straight.landed, straight.net, straight.unknownCourse], [{ straight: 1, center: 0, cross: 1 }, 2, 1, 1]);
  assert.deepEqual(straight.median.opponents[0], { x: 2.75, y: 3 });
  assert.deepEqual(straight.median.hitter, { x: 2, y: -11 });
  assert.deepEqual(center.miss, { n: 1, m: 0 });
  assert.deepEqual(result.overallMiss, { n: 4, m: 1 });
  assert.deepEqual(result.overallCourses, { straight: 1, center: 1, cross: 1 });
  // No group reaches ten shots, so nothing is marked.
  assert.equal(result.mostMisses, null);
  assert.equal(result.courseSkew, null);
});

test("ミスが多い配置 needs ten shots of known result and 10 points above the player's rate; a course mark needs ten landings and 15 points above", () => {
  const shots = (prefix: string, count: number, misses: number, frontX: number, landingX: (i: number) => number) =>
    Array.from({ length: count }, (_, i) => ({
      id: `${prefix}${i}`, result: (i < misses ? "out_long" : "legal") as Result, landing: { x: landingX(i), y: 9 }, spots: staggered(frontX),
    }));
  // 12 shots with the front player straight (6 misses, 9 of 12 to the cross),
  // 10 centre (1 miss, 4 centre), 9 cross (5 misses: too few to be marked).
  const { rows, positions } = rally([
    ...shots("s", 12, 6, 3, (i) => (i < 9 ? -3 : 3)),
    ...shots("c", 10, 1, 0, (i) => (i < 4 ? 0 : i < 7 ? 3 : -3)),
    ...shots("x", 9, 5, -3, () => 3),
  ]);
  const result = formationAnalysis(rows, positions, "A1");
  assert.deepEqual(result.overallMiss, { n: 31, m: 12 });
  // 6/12 = 50% is 11 points above 12/31 = 39%; 5/9 is higher but under ten shots.
  assert.equal(result.mostMisses, "staggered|staggered|straight");
  // Cross: 9/12 = 75% against 12/31 = 39% overall; centre in "c" is 40% against 13%.
  assert.deepEqual(result.overallCourses, { straight: 15, center: 4, cross: 12 });
  assert.deepEqual(result.courseSkew, { key: "staggered|staggered|straight", course: "cross", share: { n: 12, m: 9 } });

  // A rate equal to the player's own is not marked.
  const even = rally(shots("e", 10, 2, 3, () => 0));
  assert.equal(formationAnalysis(even.rows, even.positions, "A1").mostMisses, null);
  // Exactly 10 points above is marked: 3/10 against 4/20; 3/10 against 5/20 is not.
  const tenAbove = rally([...shots("a", 10, 3, 3, () => 0), ...shots("b", 10, 1, 0, () => 0)]);
  assert.equal(formationAnalysis(tenAbove.rows, tenAbove.positions, "A1").mostMisses, "staggered|staggered|straight");
  const fiveAbove = rally([...shots("a", 10, 3, 3, () => 0), ...shots("b", 10, 2, 0, () => 0)]);
  assert.equal(formationAnalysis(fiveAbove.rows, fiveAbove.positions, "A1").mostMisses, null);

  // Exactly 15 points above the overall share counts, just under does not.
  // "a": centre 10, straight 5, cross 5 of 20; "b": centre 4, straight 8, cross 8.
  // Centre overall 14/40 = 35%, in "a" 50%; every other course is closer.
  const a = (i: number) => (i < 10 ? 0 : i < 15 ? 3 : -3);
  const exact = rally([...shots("a", 20, 0, 3, a), ...shots("b", 20, 0, 0, (i) => (i < 4 ? 0 : i < 12 ? 3 : -3))]);
  assert.deepEqual(formationAnalysis(exact.rows, exact.positions, "A1").courseSkew, { key: "staggered|staggered|straight", course: "center", share: { n: 20, m: 10 } });
  // With 5 centre in "b", centre is 15/40 = 37.5% overall: "a" is 12.5 points above.
  const under = rally([...shots("a", 20, 0, 3, a), ...shots("b", 20, 0, 0, (i) => (i < 5 ? 0 : i < 13 ? 3 : -3))]);
  assert.equal(formationAnalysis(under.rows, under.positions, "A1").courseSkew, null);
});

test("a shot whose positions put the hitter on another side than the shot row fails loudly", () => {
  const { rows, positions } = rally([{ id: "1", result: "legal", landing: { x: 0, y: 9 }, spots: staggered(3) }]);
  const wrong = rows.map((row) => ({ ...row, practicalPopulation: { ...row.practicalPopulation!, side: "B" as const } }));
  assert.throws(() => formationAnalysis(wrong, positions, "A1"), /puts A1 on side B, its positions on side A/);
});

test("the demo positions give every own and opponent formation, every opponent front lane, and agree with the drawer", () => {
  const seen = new Set<string>();
  for (const m of matches) {
    const rows = demoShotPage(m.id)!.shots;
    const positions = demoPositionPage(m.id, 0, 100_000)!.positions;
    // Every rally shot has the four positions rows at contact.
    const contact = new Set(positions.filter(({ phase }) => phase === "shot_contact").map(({ shotId }) => shotId));
    for (const row of rows) if (row.role !== "serve") assert.ok(contact.has(row.id), `${m.id} ${row.id}`);
    for (const player of m.players) {
      const result = formationAnalysis(rows, positions, player.id);
      for (const group of result.groups) {
        seen.add(`own:${group.key.own}`);
        seen.add(`opponent:${group.key.opponent}`);
        if (group.key.opponentFront) seen.add(`front:${group.key.opponentFront}`);
        // Hitter at X ≥ 0 and on the negative half; opponents on the positive half.
        assert.ok(group.median.hitter.x >= 0 && group.median.hitter.y < 0, `${m.id} ${player.id}`);
        for (const opponent of group.median.opponents) assert.ok(opponent.y > 0);
      }
    }
  }
  assert.deepEqual([...seen].sort(), [
    ...PAIR_FORMATIONS.map((f) => `own:${f}`), ...PAIR_FORMATIONS.map((f) => `opponent:${f}`), ...LATERALS.map((l) => `front:${l}`),
  ].sort());
});

// ---- Important points ------------------------------------------------------

/** The scores before each point of a game played out as the winners say. */
function scoresBefore(winners: string): { A: number; B: number }[] {
  const score = { A: 0, B: 0 };
  return [...winners].map((winner) => {
    const before = { ...score };
    score[winner as SideId]++;
    return before;
  });
}

test("a point is 重要 at a game point of either side, advantage included, and at deuce, in regular and final games", () => {
  // Regular game to 4: A A B B A B A A → 0-0 1-0 2-0 2-1 2-2 3-2 3-3 4-3.
  assert.deepEqual(scoresBefore("AABBABAA").map((points) => isImportantScore(points, false)),
    [false, false, false, false, false, true, true, true]);
  // A love game: the fourth point is the game point.
  assert.deepEqual(scoresBefore("BBBB").map((points) => isImportantScore(points, false)), [false, false, false, true]);
  // Long deuce: 3-3, 4-3, 4-4, 4-5 are all important.
  assert.deepEqual(scoresBefore("ABABABABBB").slice(6).map((points) => isImportantScore(points, false)), [true, true, true, true]);
  // Final game to 7: 3-3 is plain, 6-x is a game point, 6-6 is deuce.
  assert.equal(isImportantScore({ A: 3, B: 3 }, true), false);
  assert.equal(isImportantScore({ A: 5, B: 5 }, true), false);
  assert.equal(isImportantScore({ A: 6, B: 2 }, true), true);
  assert.equal(isImportantScore({ A: 4, B: 6 }, true), true);
  assert.equal(isImportantScore({ A: 6, B: 6 }, true), true);
  assert.equal(isImportantScore({ A: 7, B: 6 }, true), true);
  assert.deepEqual(scoresBefore("AAAAAABBBBBBA").map((points) => isImportantScore(points, true)),
    [false, false, false, false, false, false, true, true, true, true, true, true, true]);
});

const pointTemplate = match.points.find((p) => p.shots.length >= 2 && p.winner && p.server)!;

/** A point of pair A against B, ended by `cause` and lost by `loser`; the last shot is the loser's on an error. */
function handPoint(id: string, gameIndex: number | null, before: { A: number; B: number } | null, loser: SideId, cause: Point["terminalCause"], by: string, rallyLength: number | null): Point {
  const last = { ...pointTemplate.shots.at(-1)!, hitter: { ...pointTemplate.shots.at(-1)!.hitter, side: SIDE_OF[by], playerId: by, status: "confirmed" as const } };
  return {
    ...pointTemplate, id, gameIndex, rallyLength, terminalCause: cause,
    scoreBefore: before === null ? null : { games: { A: 0, B: 0 }, points: before },
    winner: { ...pointTemplate.winner!, side: loser === "A" ? "B" : "A", status: "confirmed" },
    shots: [last],
  };
}

test("for one player, the own-error share splits into 重要 and 通常, and each rally bucket has the pair's wins and the own errors", () => {
  const games = [{ index: 0, isFinalGame: false }, { index: 1, isFinalGame: true }] as Game[];
  const points = [
    handPoint("p1", 0, { A: 0, B: 0 }, "A", "net_error", "A1", 2),
    handPoint("p2", 0, { A: 3, B: 3 }, "A", "out_long", "A1", 5),
    handPoint("p3", 0, { A: 3, B: 2 }, "B", "net_error", "B1", 9),
    handPoint("p4", 1, { A: 3, B: 3 }, "A", "net_error", "A2", 0),
    handPoint("p5", 1, { A: 6, B: 5 }, "A", "winner", "B2", 4),
    handPoint("p6", null, { A: 0, B: 0 }, "B", "net_error", "B2", null),
  ];
  const result: Pressure = pressure(points, games, "A1", "A");
  assert.deepEqual([result.ownErrors.important.n, result.ownErrors.important.m, result.ownErrors.important.pointIds], [3, 1, ["p2"]]);
  assert.deepEqual([result.ownErrors.normal.n, result.ownErrors.normal.m, result.ownErrors.normal.pointIds], [2, 1, ["p1"]]);
  assert.equal(result.unknownImportance, 1);
  assert.deepEqual(result.rally.short, { won: { n: 2, m: 0 }, ownErrors: ["p1"], pointIds: ["p1", "p4"] });
  assert.deepEqual(result.rally.middle, { won: { n: 2, m: 0 }, ownErrors: ["p2"], pointIds: ["p2", "p5"] });
  assert.deepEqual(result.rally.long, { won: { n: 1, m: 1 }, ownErrors: [], pointIds: ["p3"] });
  assert.equal(result.unknownRally, 1);
  assert.equal(pointImportance({ scoreBefore: null, gameIndex: 0 }, new Map(games.map((g) => [g.index, g]))), null);
  assert.equal(pointImportance({ scoreBefore: points[0].scoreBefore, gameIndex: 7 }, new Map(games.map((g) => [g.index, g]))), null);
  assert.deepEqual(RALLY_BUCKETS.map(({ id }) => id), ["short", "middle", "long"]);
  assert.deepEqual([0, 3, 4, 6, 7, 30].map(rallyBucket), ["short", "short", "middle", "middle", "long", "long"]);
  assert.equal(rallyBucket(null), null);
  assert.throws(() => rallyBucket(-1), /Invalid rally length/);
});

test("points whose ending cannot be attributed are counted, with the ones the pair lost (#4838 Meiji V6: 12 of 69)", () => {
  const unknownHitter = handPoint("q2", 0, { A: 1, B: 0 }, "A", "out_long", "A1", 3);
  const points = [
    handPoint("q1", 0, { A: 0, B: 0 }, "A", "unknown", "A1", 2),
    { ...unknownHitter, shots: [{ ...unknownHitter.shots[0], hitter: { ...unknownHitter.shots[0].hitter, playerId: null } }] },
    handPoint("q3", 0, { A: 1, B: 1 }, "B", "unknown", "B1", 2),
    handPoint("q4", 0, { A: 1, B: 2 }, "A", "net_error", "A1", 2),
    { ...handPoint("q5", 0, { A: 1, B: 3 }, "A", "net_error", "A1", 2), winner: null },
  ];
  const errors = ownErrors(points, "A1", "A");
  // q1 and q2 were lost by A; q3 was lost by B; q5 has no winner, so nobody is known to have lost it.
  assert.deepEqual(errors.unattributed, { all: 4, lost: 2 });
  assert.deepEqual(errors.lostPoints, ["q4"]);
  assert.deepEqual(ownErrors(points, "B1", "B").unattributed, { all: 4, lost: 1 });
  assert.deepEqual(ownErrors(points, "nobody", null).unattributed, { all: 4, lost: null });
  // The same points are the ones 重要ポイント leaves out of its shares.
  const result = pressure(points, [{ index: 0, isFinalGame: false } as Game], "A1", "A");
  assert.equal(result.ownErrors.important.n + result.ownErrors.normal.n, points.length - errors.unattributed.all);
});

test("the demo's regular and final games produce important points, and every rally bucket", () => {
  for (const m of matches) {
    const finals = m.games.filter(({ isFinalGame }) => isFinalGame);
    assert.ok(finals.length <= 1);
    const card = m.players[0];
    const result = pressure(m.points, m.games, card.id, m.sides.find(({ players }) => players.some(({ id }) => id === card.id))!.id);
    assert.ok(result.ownErrors.important.n > 0 && result.ownErrors.normal.n > 0, m.id);
  }
});

// ---- 今日の3つ -------------------------------------------------------------

const noFormation: FormationAnalysis | null = null;
const emptyPressure = pressure([], [], "A1", "A");

function input(overrides: Partial<InsightInput>): InsightInput {
  return {
    keyNumbers: { first_serve_in: null, serve_points_won: null, return_miss: null, own_error_share: null },
    losses: { lost: null, kinds: [] },
    grid: null,
    formation: noFormation,
    pressure: emptyPressure,
    ...overrides,
  };
}

const share = (n: number, m: number) => ({ n, m, estimated: false, value: m / n });

test("each card cites one number of ten items or more, and a slot without a rule is left out", () => {
  assert.deepEqual(playerInsights(input({})), []);
  // Nine first serves in nine is not a strength.
  assert.deepEqual(playerInsights(input({ keyNumbers: { ...input({}).keyNumbers, first_serve_in: share(9, 9) } })), []);
  const strong = playerInsights(input({ keyNumbers: { ...input({}).keyNumbers, first_serve_in: share(16, 13) } }));
  assert.deepEqual(strong.map(({ tone, rule, figure, section }) => [tone, rule, figure, section]), [["strength", "S1", "81%（16本中13本）", "key-numbers"]]);
  // 69% is neither a strength (≥ 70%) nor an issue (< 60%).
  assert.deepEqual(playerInsights(input({ keyNumbers: { ...input({}).keyNumbers, first_serve_in: share(13, 9) } })), []);
  const weak = playerInsights(input({ keyNumbers: { ...input({}).keyNumbers, first_serve_in: share(20, 11), return_miss: share(10, 1) } }));
  assert.deepEqual(weak.map(({ rule }) => rule), ["S3", "I5"]);
});

test("an issue prefers the worst shot cell, then the arrangement with more misses, then important points", () => {
  const cell = (stroke: "forehand" | "backhand", n: number, m: number) => ({
    stroke, zone: "baseline" as const, n, m, estimated: false,
    shots: Array.from({ length: n }, (_, i) => ({ shotId: `${stroke}-${i}`, pointId: `p-${stroke}-${i}`, miss: i < m })),
  });
  const grid = { rows: [{ zone: "baseline" as const, cells: [cell("forehand", 12, 4), cell("backhand", 10, 1), cell("forehand", 5, 4)] }], estimated: false, total: 27 };
  const cards = playerInsights(input({ grid }));
  assert.deepEqual(cards.map(({ rule, figure }) => [rule, figure]), [["S4", "ミス10%（10本中1本）"], ["I1", "ミス33%（12本中4本）"]]);
  assert.equal(cards[1].items?.length, 12);
  assert.equal(cards[1].section, "shots");

  const group = { key: { own: "staggered", opponent: "staggered", opponentFront: "straight" }, miss: { n: 12, m: 5 }, shots: [{ shotId: "s", pointId: "p" }] } as unknown as FormationGroup;
  // The card follows the badge, whose rule is tested above.
  const formation = { groups: [group], mostMisses: "staggered|staggered|straight", courseSkew: null, overallMiss: { n: 40, m: 8 } } as unknown as FormationAnalysis;
  assert.deepEqual(playerInsights(input({ formation })).map(({ rule, title, section }) => [rule, title, section]),
    [["I2", "相手が雁行陣・前衛ストレート側のときミスが多い", "formation"]]);
  assert.deepEqual(playerInsights(input({ formation: { ...formation, mostMisses: null } })), []);

  const important = { ...emptyPressure, ownErrors: { important: { n: 10, m: 3, pointIds: ["a", "b", "c"] }, normal: { n: 20, m: 4, pointIds: [] } } };
  assert.deepEqual(playerInsights(input({ pressure: important })).map(({ rule, figure }) => [rule, figure]), [["I3", "30%（10点中3点）"]]);
  // 29% against 20% is under ten points apart.
  const close = { ...emptyPressure, ownErrors: { important: { n: 14, m: 4, pointIds: [] }, normal: { n: 20, m: 4, pointIds: [] } } };
  assert.deepEqual(playerInsights(input({ pressure: close })), []);
});

test("the practice card names the most common own error when it is 40% of them from ten lost points", () => {
  const losses = { lost: 12, kinds: [{ kind: "net_error" as const, pointIds: ["a", "b", "c"] }, { kind: "out_long" as const, pointIds: ["d", "e"] }] };
  const [card] = playerInsights(input({ losses }));
  assert.deepEqual([card.rule, card.figure, card.items], ["P1", "ネット 3点（自分のミス5点中）", ["a", "b", "c"].map((pointId) => ({ pointId, shotId: null }))]);
  assert.deepEqual(playerInsights(input({ losses: { ...losses, lost: 9 } })), []);
  assert.deepEqual(playerInsights(input({ losses: { lost: 12, kinds: [{ kind: "net_error", pointIds: ["a", "b"] }] } })), []);
});

test("every demo player's cards cite their own numbers and link to implemented sections", () => {
  for (const m of matches) {
    const page = buildAnalysisPage({
      match: m, shotRows: demoShotPage(m.id)!.shots, shotTable: shotMetricTable(m), serves: demoServeAnalysis(m.id)!,
      positions: demoPositionPage(m.id, 0, 100_000)!, shotPoses: demoShotPosePage(m.id, 0, 100_000)!,
    });
    for (const [playerId, analysis] of Object.entries(page.byPlayer)) {
      assert.ok(analysis.insights.length <= 3);
      assert.deepEqual(analysis.insights.map(({ tone }) => tone), ["strength", "issue", "practice"].filter((tone) => analysis.insights.some((card) => card.tone === tone)));
      for (const card of analysis.insights) {
        assert.match(card.figure, /\d+%|\d+点/, `${m.id} ${playerId} ${card.rule}`);
        const key = card.rule === "S1" || card.rule === "I5" ? analysis.keyNumbers.first_serve_in : null;
        if (key) assert.ok(card.figure.includes(`${key.n}本中${key.m}本`));
      }
    }
  }
});

// ---- フォームの違い ------------------------------------------------------------

const posePage = demoShotPosePage(match.id, 0, 100_000)!;
const poseTemplate = posePage.rows.find((row) => row.poseMissingReason === null && row.outcome.group === "success")!;
const POSE_DEFINITION = posePage.definition;

interface PoseSpec {
  stroke?: ShotPoseRow["stroke"];
  player?: string;
  outcome?: "success" | "held" | Exclude<ShotPoseMissKind, "serve_fault">;
  point?: string;
  trunk: number | null;
  knee: number | null;
}

let poseId = 0;
/** A checked-shape row: a success, a miss of the given kind or a held outcome, with the values or a weak-views hold. */
function poseRow({ stroke = "forehand", player = "A2", outcome = "success", point, trunk, knee }: PoseSpec): ShotPoseRow {
  poseId += 1;
  const value = (valueDeg: number | null) =>
    valueDeg === null
      ? { valueDeg: null, missingReason: "weak_views", windowCoverage: 1, timingSpreadDeg: null }
      : { valueDeg, missingReason: null, windowCoverage: 1, timingSpreadDeg: 1 };
  const label: ShotPoseRow["outcome"] =
    outcome === "success"
      ? { group: "success", basis: "continued_play", missKind: null, heldReason: null, routes: ["continued_play"], sources: [], outcomeGtLabelIds: [] }
      : outcome === "held"
        ? { group: "held", basis: null, missKind: null, heldReason: "outcome_unconfirmed", routes: [], sources: [], outcomeGtLabelIds: [] }
        : { group: "miss", basis: "reviewed_terminal_error", missKind: outcome, heldReason: null, routes: ["outcome_gt_terminal_cause"], sources: ["human_reviewed"], outcomeGtLabelIds: [] };
  return {
    ...poseTemplate, shotId: `s-${poseId}`, pointId: point ?? `p-${poseId}`, stroke, playerId: player, outcome: label,
    trunkLean: value(trunk), kneeFlexion: value(knee),
  };
}

function poses(rows: ShotPoseRow[]) {
  return { rows, groups: shotPoseGroups(rows, POSE_DEFINITION), definition: POSE_DEFINITION };
}

const sameFive = (outcome: PoseSpec["outcome"], trunk: number[], knee: (number | null)[], extra: Partial<PoseSpec> = {}) =>
  trunk.map((value, i) => poseRow({ outcome, trunk: value, knee: knee[i], ...extra }));

const kinds = (marks: FormMarks | undefined) => (marks?.kind === "dots" ? marks.dots.map((dot) => dot.kind) : marks?.kind);

test("a stroke draws a band for a group of five shots from five points, each miss as a dot below that, and only counts when no group has five", () => {
  poseId = 0;
  const rows = [
    // Forehand: six successes, three misses (one without a knee value), so the miss group is dots.
    ...sameFive("success", [10, 12, 14, 16, 18, 14], [30, 32, 34, 36, 38, 34]),
    poseRow({ outcome: "net_error", trunk: 20, knee: 26 }),
    poseRow({ outcome: "out_long", trunk: 24, knee: null }),
    poseRow({ outcome: "out_wide", trunk: 22, knee: 28 }),
    // A held forehand is left out of the row and counted apart.
    poseRow({ outcome: "held", trunk: 15, knee: 35 }),
    // Backhand: four successes and two misses: counts only.
    ...sameFive("success", [11, 12, 13, 14], [31, 32, 33, 34], { stroke: "backhand" }),
    ...sameFive("net_error", [20, 21], [25, 26], { stroke: "backhand" }),
    // Smash: five successes from four points is below the rule too.
    ...sameFive("success", [30, 31, 32, 33, 34], [20, 21, 22, 23, 24], { stroke: "smash" }).map((row, i) => ({ ...row, pointId: `smash-${Math.min(i, 3)}` })),
    // Serves and other players are not this player's form rows.
    poseRow({ stroke: "serve_overhead", trunk: 10, knee: 20 }),
    poseRow({ player: "A1", trunk: 10, knee: 20 }),
  ];
  const form = formAnalysis(poses(rows), "A2");
  assert.deepEqual(form.rows.map(({ stroke, successCount, missCount }) => [stroke, successCount, missCount]), [
    ["forehand", 6, 3], ["backhand", 4, 2], ["smash", 5, 0],
  ]);
  const [forehand, backhand, smash] = form.rows;
  assert.deepEqual(forehand.features.trunkLean?.success, { kind: "band", band: { q1: 12.5, median: 14, q3: 15.5, exampleShotId: "s-3" } });
  assert.deepEqual(kinds(forehand.features.trunkLean?.miss), ["net_error", "out_long", "out_wide"]);
  // The miss without a knee value has no knee dot.
  assert.deepEqual(kinds(forehand.features.kneeFlexion?.miss), ["net_error", "out_wide"]);
  assert.equal(forehand.reading, null, "a reading needs two bands");
  // The representatives are nearest each group's trunk median (14° and 22°).
  assert.deepEqual(forehand.compare, { success: { shotId: "s-3", pointId: "p-3", kind: null }, miss: { shotId: "s-9", pointId: "p-9", kind: "out_wide" } });
  assert.deepEqual([backhand.features, smash.features], [{ trunkLean: null, kneeFlexion: null }, { trunkLean: null, kneeFlexion: null }]);
  assert.deepEqual(form.excluded, { resultUnknown: 1, missing: { trunkLean: 0, kneeFlexion: 1 } });
  // One scale per feature for every row: it holds the bands and dots on multiples of 5°.
  assert.deepEqual(form.scales.trunkLean, { min: 10, max: 30, ticks: [10, 20, 30] });
  assert.deepEqual(form.scales.kneeFlexion, { min: 20, max: 40, ticks: [20, 30, 40] });
  assert.equal(form.defaultStroke, "forehand");
});

test("two bands make a reading line only when their medians differ by more than the timing gate", () => {
  const band = (median: number): FormMarks => ({ kind: "band", band: { q1: median - 2, median, q3: median + 2, exampleShotId: null } });
  const gates = { trunkLean: POSE_DEFINITION.timingGatesDeg.trunkLeanDeg, kneeFlexion: POSE_DEFINITION.timingGatesDeg.kneeFlexionDeg };
  assert.deepEqual(gates, { trunkLean: 8, kneeFlexion: 12 });
  const features = (trunk: [number, number] | null, knee: [number, number] | null): Record<"trunkLean" | "kneeFlexion", FormFeature | null> => ({
    trunkLean: trunk && { success: band(trunk[0]), miss: band(trunk[1]) },
    kneeFlexion: knee && { success: band(knee[0]), miss: band(knee[1]) },
  });
  assert.equal(formReading(features([14, 22], [30, 18]), gates), null, "exactly the gate is not more than it");
  assert.equal(formReading(features([14, 22.6], null), gates), "ミスのときは体幹の傾きが約9°大きい傾向");
  assert.equal(formReading(features([24, 14], [30, 43.4]), gates), "ミスのときは体幹の傾きが約10°小さく、膝の曲がりが約13°深い傾向");
  assert.equal(formReading(features(null, [36, 20]), gates), "ミスのときは膝の曲がりが約16°浅い傾向");
  const dots: FormFeature = { success: band(14), miss: { kind: "dots", dots: [{ shotId: "s", pointId: "p", valueDeg: 40, kind: "net_error" }] } };
  assert.equal(formReading({ trunkLean: dots, kneeFlexion: null }, gates), null, "a dot is never read as a tendency");

  // From the rows: five misses from five points against six successes, 10° apart in trunk lean.
  poseId = 0;
  const rows = [
    ...sameFive("success", [10, 12, 14, 16, 18, 14], [30, 32, 34, 36, 38, 34]),
    ...sameFive("net_error", [20, 22, 24, 26, 28], [28, 30, 32, 34, 36]),
  ];
  const [forehand] = formAnalysis(poses(rows), "A2").rows;
  assert.equal(forehand.features.trunkLean?.miss.kind, "band");
  assert.equal(forehand.reading, "ミスのときは体幹の傾きが約10°大きい傾向");
});

test("the comparison opens on the forehand when the player has one, else on the stroke with the most misses", () => {
  const row = (stroke: "forehand" | "backhand" | "volley_forehand" | "smash", missCount: number) => ({ stroke, missCount });
  assert.equal(defaultFormStroke([row("backhand", 4), row("forehand", 0), row("smash", 9)]), "forehand");
  assert.equal(defaultFormStroke([row("backhand", 1), row("volley_forehand", 3), row("smash", 3)]), "volley_forehand");
  assert.equal(defaultFormStroke([row("backhand", 0), row("smash", 0)]), "backhand");
  assert.equal(defaultFormStroke([]), null);
});

test("a form scale holds every value with a margin, on multiples of 5°, at least 20° wide", () => {
  // Too narrow a range widens on both sides.
  assert.deepEqual(formScale([12.4, 13]), { min: 5, max: 25, ticks: [10, 20] });
  assert.deepEqual(formScale([3, 71]), { min: 0, max: 75, ticks: [0, 20, 40, 60] });
  assert.deepEqual(formScale([178]), { min: 160, max: 180, ticks: [160, 170, 180] });
  assert.equal(formScale([]), null);
});

test("the demo has both paths: misses as dots in every match, and one stroke with a band for both groups", () => {
  const paths = matches.flatMap((m) => {
    const page = demoShotPosePage(m.id, 0, 100_000)!;
    return m.players.flatMap((player) => formAnalysis(page, player.id).rows.map((row) => ({ match: m.id, player: player.id, row })));
  });
  for (const m of matches) {
    assert.ok(paths.some(({ match: id, row }) => id === m.id && row.features.trunkLean?.miss.kind === "dots" && row.features.trunkLean.miss.dots.length > 0), m.id);
  }
  const both = paths.filter(({ row }) => row.features.trunkLean?.success.kind === "band" && row.features.trunkLean.miss.kind === "band");
  assert.deepEqual(both.map(({ match: id, player, row }) => [id, player, row.stroke]), [["demo-003", "A2", "forehand"]]);
  assert.match(both[0].row.reading ?? "", /^ミスのときは体幹の傾きが約\d+°大きい傾向$/);
});
