/**
 * フォームの比較: which measures are read for a stroke, when a difference is put
 * into words, which real shot stands for a set of shots, and what the person's
 * choice compares.
 */
import assert from "node:assert/strict";
import test from "node:test";

import {
  compareForms, defaultFormStroke, FORM_GATES, FORM_MEASURE_IDS, FORM_MIN_SHOTS, FORM_STROKES, formDifference, formMeasures, formScale, formValue,
  playerForm, typicalForm, unusualForm, type FormMeasureId, type FormShot, type FormStroke,
} from "../src/lib/analysis/form";
import { changeFormChoice, formNote, formStudy, measureNote, readFormChoice } from "../src/lib/analysis/form-study";
import type { AnalysisPage } from "../src/lib/analysis/page-model";
import type { ShotPoseRow } from "../src/lib/contract/shot-pose";
import { demoShotPosePage } from "../src/lib/demo/shot-poses";
import { formScene } from "../src/lib/stage/form-scene";
import { demoPages } from "./support/pages";

const pages = demoPages();
const template = demoShotPosePage(pages[0].match.id, 0, 100_000)!.rows.find(({ contactForm, kneeFlexion, trunkLean }) =>
  contactForm?.velocity && kneeFlexion.valueDeg !== null && trunkLean.valueDeg !== null)!;

// ---- From the API's row to the hitter's own axes ---------------------------

test("a shot reads the same from either end: right, towards the net and up from under the hips", () => {
  const form = template.contactForm!;
  const row = (forward: 1 | -1, shotId: string): ShotPoseRow => ({
    ...template, shotId, playerId: "me", stroke: "forehand",
    // 0.8 m to the hitter's right, 0.3 m towards the net, 0.9 m up; the hips move 1.2 m/s to the right and 1.6 m/s forward.
    contactForm: { ...form, hip: [2 * forward, -10 * forward, 0.9], ball: [2.8 * forward, -9.7 * forward, 0.9], heightM: 0.9, frontM: 0.3, sideM: 0.8, velocity: [1.2 * forward, 1.6 * forward], speedMps: 2, forwardSpeedMps: 1.6 },
  });
  const { groups: [group] } = playerForm([row(1, "near"), row(-1, "far")], "me", () => null);
  assert.deepEqual(group.shots.map(({ contact }) => contact!.ball), [[0.8, 0.3, 0.9], [0.8, 0.3, 0.9]]);
  assert.deepEqual(group.shots.map(({ contact }) => contact!.velocity), [[1.2, 1.6], [1.2, 1.6]]);
  assert.deepEqual(group.shots.map(({ contact }) => contact!.hips), [[2, -10], [-2, 10]]);
  assert.deepEqual([group.shots[0].values.height, group.shots[0].values.front, group.shots[0].values.side, group.shots[0].values.speed], [0.9, 0.3, 0.8, 2]);
  assert.equal(group.contactSide, 1);
});

test("a stroke only reads the measures its cameras agree on, and a shot without any is left out", () => {
  const rows = FORM_STROKES.map((stroke): ShotPoseRow => ({ ...template, shotId: stroke, playerId: "me", stroke }));
  const unmeasured: ShotPoseRow = {
    ...template, shotId: "none", playerId: "me", stroke: "forehand", contactForm: null, contactFormMissingReason: "trajectory_coverage_gap",
    trunkLean: { ...template.trunkLean, valueDeg: null, missingReason: "weak_views" }, kneeFlexion: { ...template.kneeFlexion, valueDeg: null, missingReason: "weak_views" },
  };
  const others: ShotPoseRow[] = [{ ...template, playerId: "you" }, { ...template, playerId: "me", stroke: "volley_center" }];
  const form = playerForm([...rows, unmeasured, ...others], "me", () => false);
  assert.deepEqual(form.groups.map(({ stroke }) => stroke), [...FORM_STROKES]);
  const read = Object.fromEntries(form.groups.map(({ stroke, shots }) => [stroke, Object.keys(shots[0].values)]));
  assert.deepEqual(read.forehand, [...FORM_MEASURE_IDS]);
  assert.deepEqual(read.smash, ["height", "front", "side", "speed"], "the cameras disagree on the posture of a smash");
  assert.deepEqual(read.serve_overhead, ["height", "front", "side", "knee"], "the hips of a serve have no reliable speed");
  assert.deepEqual([form.total, form.withoutContact, form.withoutPosture], [FORM_STROKES.length + 1, 1, 1]);
});

/** A shot met `x` metres to the right of the hips. */
const met = (stroke: FormStroke, x: number, i: number, playerId = "me"): ShotPoseRow => ({
  ...template, shotId: `${playerId}-${stroke}-${i}`, playerId, stroke, contactForm: { ...template.contactForm!, hip: [0, -10, 0.9], ball: [x, -9.7, 0.9] },
});

test("the hand is read from forehands and backhands; a ball overhead may be on either side of the hips", () => {
  const read = (rows: ShotPoseRow[]) => {
    const { hand, groups } = playerForm(rows, "me", () => null);
    return [hand, Object.fromEntries(groups.map(({ stroke, contactSide }) => [stroke, contactSide]))];
  };
  // A right-hander who tosses to the left, as seen in a real match, and one forehand read on the wrong side.
  const right = [met("forehand", 0.8, 1), met("forehand", 0.7, 2), met("forehand", -0.3, 3), met("backhand", -0.5, 1), met("serve_overhead", -0.2, 1), met("serve_overhead", -0.2, 2)];
  assert.deepEqual(read(right), [1, { forehand: 1, backhand: -1, serve_overhead: 1 }]);
  const left = right.map((row) => ({ ...row, contactForm: { ...row.contactForm!, ball: [-row.contactForm!.ball[0], -9.7, 0.9] as [number, number, number] } }));
  assert.deepEqual(read(left), [-1, { forehand: -1, backhand: 1, serve_overhead: -1 }]);
  assert.deepEqual(read([met("serve_overhead", -0.2, 1)]), [null, { serve_overhead: 1 }]);
});

test("two right-handers are never mirrored, on whichever side of the hips they meet a serve", () => {
  const [page] = pages;
  const [me, you] = page.players;
  const formOf = (id: string, toss: number, hand: 1 | -1) => playerForm([met("forehand", 0.8 * hand, 1, id), met("serve_overhead", toss, 1, id)], id, () => null);
  const scene = (hand: 1 | -1) => {
    const byPlayer = { ...page.byPlayer, [me.id]: { ...page.byPlayer[me.id], form: formOf(me.id, 0.2, 1) }, [you.id]: { ...page.byPlayer[you.id], form: formOf(you.id, -0.2, hand) } };
    return formScene(formStudy({ ...page, byPlayer }, me, changeFormChoice(changeFormChoice(null, { stroke: "serve_overhead" }), { target: `player:${you.id}` }))!);
  };
  assert.deepEqual([scene(1).actors[1].mirrored, scene(1).note], [false, null]);
  assert.equal(scene(-1).actors[1].mirrored, true);
  assert.match(scene(-1).note!, /左右反転（利き手が逆のため）/);
});

// ---- Words for a difference ------------------------------------------------

const shot = (shotId: string, values: FormShot["values"]): FormShot => ({ shotId, pointId: `p-${shotId}`, miss: null, values, contact: null });
const set = (id: FormMeasureId, values: readonly number[]) => values.map((value, i) => shot(`${id}-${i}`, { [id]: value }));

test("a difference is told only above the stroke's gate and with five measured shots on both sides", () => {
  const gate = FORM_GATES.forehand.height!;
  assert.deepEqual([gate, FORM_MIN_SHOTS], [0.15, 5]);
  assert.equal(formDifference("forehand", "height", 0.9, 0.9 - gate), null, "exactly the gate may be the cameras' own");
  assert.equal(formDifference("forehand", "height", 0.9, 0.7), "打点が約0.20 m高い");
  assert.equal(formDifference("forehand", "height", 0.7, 0.9), "打点が約0.20 m低い");
  // The same gap is within the error of a backhand, whose gate is wider.
  assert.equal(formDifference("backhand", "height", 0.9, 0.72), null);
  assert.equal(formDifference("serve_overhead", "trunk", 40, 10), null, "a measure that is not read has no words");

  const [low, high] = [[0.6, 0.62, 0.64, 0.66, 0.68], [0.9, 0.92, 0.94, 0.96, 0.98]];
  const height = (a: number[], b: number[]) => compareForms("forehand", set("height", a), set("height", b)).find(({ id }) => id === "height")!;
  assert.deepEqual(height(low, high), { id: "height", a: { median: 0.64, count: 5 }, b: { median: 0.94, count: 5 }, judged: true, reading: "打点が約0.30 m低い" });
  assert.deepEqual([height(low.slice(1), high).judged, height(low.slice(1), high).reading], [false, null], "four shots are not a tendency");
  assert.equal(height(low, high.slice(1)).reading, null);
  assert.deepEqual(height([], high).a, { median: null, count: 0 });
});

test("the difference is that of the two values as they are written", () => {
  // 1.04 and 0.46 stand as 1.0 and 0.5 m/s, so the words say 0.5, not 0.6.
  assert.deepEqual([formValue("speed", 1.04), formValue("speed", 0.46)], ["1.0 m/s", "0.5 m/s"]);
  assert.equal(formDifference("forehand", "speed", 1.04, 0.46), "腰の動きが約0.5 m/s速い");
  assert.deepEqual([formValue("height", 0.834), formValue("trunk", 15.4)], ["0.83 m", "15°"]);
  assert.equal(formValue("front", -0.004), "0.00 m", "a zero has no sign");
});

test("a stroke's gates name exactly the measures it shows", () => {
  for (const stroke of FORM_STROKES) assert.deepEqual(formMeasures(stroke), FORM_MEASURE_IDS.filter((id) => id in FORM_GATES[stroke]));
});

// ---- The shot that stands for a set ----------------------------------------

test("the example of a set is a real shot near every median, never an outlier in one measure", () => {
  const shots = [
    shot("low", { height: 0.5, front: 0.3 }),
    // At the middle height, but met far behind.
    shot("late", { height: 0.8, front: -0.6 }),
    shot("typical", { height: 0.82, front: 0.32 }),
    shot("high", { height: 1.2, front: 0.35 }),
    shot("half", { height: 0.8 }),
  ];
  assert.equal(typicalForm("forehand", shots)!.shotId, "typical");
  assert.equal(typicalForm("forehand", []), null);
  // The most different one is read on every measure, so a shot without one of them is passed over.
  assert.equal(unusualForm("forehand", shots, shots[2])!.shotId, "late");
  assert.equal(unusualForm("forehand", [shots[2], shots[4]], shots[2])!.shotId, "half", "unless there is no other");
  assert.equal(unusualForm("forehand", [shots[2]], shots[2]), null);
});

test("a scale holds every value inside its ends and has a few round ticks", () => {
  for (const [id, values] of [["height", [0.21, 1.63]], ["front", [-0.44, 0.02, 1.1]], ["speed", [0.1, 4.6]], ["trunk", [0, 49]], ["knee", [8, 74]], ["height", [2.51]], ["trunk", [12, 12]]] as const) {
    const { min, max, ticks } = formScale(id, values)!;
    assert.ok(values.every((value) => value > min && value < max), `${id} ${values}`);
    assert.ok(ticks.length >= 2 && ticks.length <= 7, `${id} has ${ticks.length} ticks`);
    assert.ok(ticks.every(({ value }) => value >= min && value <= max));
    assert.deepEqual(ticks.map(({ text }) => Number(text)), ticks.map(({ value }) => value), "a tick is written as the value it stands at");
  }
  assert.equal(formScale("height", []), null);
});

test("the section opens on the forehand when enough of them were measured, else on the stroke with most shots", () => {
  const group = (stroke: FormStroke, count: number) => ({ stroke, contactSide: 1 as const, shots: Array.from({ length: count }, (_, i) => shot(`${stroke}-${i}`, {})) });
  assert.equal(defaultFormStroke([group("forehand", 5), group("serve_overhead", 30)]), "forehand");
  assert.equal(defaultFormStroke([group("forehand", 4), group("backhand", 3), group("serve_overhead", 30)]), "serve_overhead");
  assert.equal(defaultFormStroke([]), null);
});

// ---- The person's choice ---------------------------------------------------

const study = (page: AnalysisPage, playerId: string, focus: string | null) => formStudy(page, page.players.find(({ id }) => id === playerId)!, focus)!;

test("a new stroke or another comparison drops the chosen shots, a new shot keeps the rest", () => {
  let focus = changeFormChoice(null, { stroke: "smash" });
  focus = changeFormChoice(focus, { target: "own" });
  focus = changeFormChoice(focus, { a: "s-1", measure: "front" });
  focus = changeFormChoice(focus, { b: "s-2" });
  assert.deepEqual(readFormChoice(focus), { stroke: "smash", target: "own", a: "s-1", b: "s-2", measure: "front" });
  assert.deepEqual(readFormChoice(changeFormChoice(focus, { a: null })), { stroke: "smash", target: "own", a: null, b: "s-2", measure: "front" });
  assert.deepEqual(readFormChoice(changeFormChoice(focus, { target: "miss" })), { stroke: "smash", target: "miss", a: null, b: null, measure: null });
  assert.deepEqual(readFormChoice(changeFormChoice(focus, { stroke: "forehand" })), { stroke: "forehand", target: "own", a: null, b: null, measure: null });
  assert.deepEqual(readFormChoice("stroke=lob&measure=wrist"), { stroke: null, target: null, a: null, b: null, measure: null });
});

test("every player, stroke and comparison of the demo has two sets of that player's or the other's shots, with one of each on the stage", () => {
  let mirrored = 0;
  const kinds = new Set<string>();
  for (const page of pages) {
    for (const player of page.players) {
      const groups = page.byPlayer[player.id].form!.groups;
      const open = study(page, player.id, null);
      assert.equal(open.stroke, defaultFormStroke(groups));
      assert.equal(open.target?.kind, "player", "a comparison with another player comes first");
      assert.equal(open.targets[0].kind === "player" && page.players.find(({ id }) => id === (open.targets[0] as { playerId: string }).playerId)!.side, player.side, "the partner leads");
      for (const { stroke, shots } of groups) {
        for (const target of study(page, player.id, changeFormChoice(null, { stroke })).targets) {
          const { a, b, comparison, measure, target: shown, unresolved } = study(page, player.id, changeFormChoice(changeFormChoice(null, { stroke }), { target: target.id }));
          assert.equal(shown!.id, target.id);
          assert.deepEqual(comparison.map(({ id }) => id), formMeasures(stroke));
          assert.ok(formMeasures(stroke).includes(measure));
          const own = new Set(shots.map(({ shotId }) => shotId));
          assert.ok(a.shots.length > 0 && a.shots.every(({ shotId }) => own.has(shotId)));
          assert.ok(a.shots.includes(a.shown) && b!.shots.includes(b!.shown) && a.shown !== b!.shown);
          kinds.add(target.kind);
          if (target.kind === "player") {
            assert.equal(b!.playerId, target.playerId);
            assert.ok(b!.shots.every(({ shotId }) => !own.has(shotId)));
            mirrored += Number(a.contactSide !== b!.contactSide);
          } else if (target.kind === "miss") {
            assert.ok(a.shots.every(({ miss }) => miss === false) && b!.shots.every(({ miss }) => miss === true));
            assert.equal(a.shots.length + b!.shots.length + unresolved, shots.length);
          } else {
            // Two single shots: their own values, and every shot of the stroke can be put beside another.
            assert.equal(a.shots.length, shots.length);
            assert.ok(comparison.every(({ id, a: first, b: second }) => first.median === (a.shown.values[id] ?? null) && second.median === (b!.shown.values[id] ?? null)));
          }
          const against = target.kind === "miss" ? "ミスのときは、" : `${b!.label}より、`;
          for (const { reading, judged, a: first, b: second } of comparison) {
            if (target.kind !== "own") assert.equal(judged, first.count >= FORM_MIN_SHOTS && second.count >= FORM_MIN_SHOTS);
            if (reading !== null) assert.ok(judged && reading.startsWith(against), `${reading} says against whom`);
          }
        }
      }
    }
  }
  assert.deepEqual([...kinds].sort(), ["miss", "own", "player"]);
  assert.ok(mirrored > 0, "the demo has a left-hander");
});

test("a choice this player does not have falls back to what the section opens with", () => {
  const page = pages[0];
  const [first, other] = page.players;
  const open = study(page, first.id, null);
  const foreign = page.byPlayer[other.id].form!.groups[0].shots[0].shotId;
  assert.deepEqual(study(page, first.id, `a=${foreign}&b=missing&target=player:nobody&measure=`), open);
  // A shot of the set takes its place and is marked as chosen; the comparison of the sets stays.
  const next = open.a.shots.find(({ shotId }) => shotId !== open.a.shown.shotId)!;
  const picked = study(page, first.id, changeFormChoice(null, { a: next.shotId }));
  assert.deepEqual([picked.a.shown.shotId, picked.a.picked, open.a.picked], [next.shotId, true, false]);
  assert.deepEqual(picked.comparison, open.comparison);
});

test("nothing is called the same that was not measured often enough", () => {
  const [page] = pages;
  const [me, you] = page.players;
  const shots = (id: string, height: number, heights: number) => Array.from({ length: 6 }, (_, i): FormShot => ({ ...shot(`${id}-${i}`, i < heights ? { height, front: 0.3 } : { front: 0.3 }) }));
  const read = (heights: number, mine = 0.68) => {
    const group = (id: string, height: number, n: number) => ({ ...page.byPlayer[id], form: { hand: 1 as const, total: 6, withoutContact: 0, withoutPosture: 0, groups: [{ stroke: "forehand" as const, contactSide: 1 as const, shots: shots(id, height, n) }] } });
    const next = formStudy({ ...page, byPlayer: { ...page.byPlayer, [me.id]: group(me.id, mine, heights), [you.id]: group(you.id, 0.92, 6) } }, me, changeFormChoice(null, { target: `player:${you.id}` }))!;
    return { note: formNote(next), height: measureNote(next, next.comparison[0]), reading: next.comparison[0].reading };
  };
  // 0.24 m apart, but only four heights on one side: that is said of the height, and not that nothing differs.
  const short = read(4);
  assert.equal(short.reading, null);
  assert.match(short.height!, new RegExp(`${me.name}は4本だけ`));
  assert.match(short.note!, /^比べられた項目には/);
  assert.deepEqual([read(6).note, read(6).reading], [null, `${you.name}より、打点が約0.24 m低い`]);
});
