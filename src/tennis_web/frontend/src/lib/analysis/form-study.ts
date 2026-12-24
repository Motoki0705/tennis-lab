/**
 * What the form section compares right now: the stroke, the two sets of shots
 * and the one shot of each that stands on the 3D stage. The person's choice is
 * a short text (the section's focus); it is read against the page every time,
 * so a part of it that this player does not have is simply not chosen.
 */
import type { AnalysisPage } from "./page-model";
import type { PlayerCard } from "./players";
import {
  compareForms, defaultFormStroke, FORM_GATES, FORM_MEASURE_IDS, FORM_MIN_SHOTS, FORM_STROKES, formDifference, formMeasures, typicalForm, unusualForm,
  type FormComparison, type FormGroup, type FormMeasureId, type FormShot, type FormStroke,
} from "./form";

/** Against whom: another player, another own shot, or the own misses. */
export type FormTarget =
  | { id: `player:${string}`; kind: "player"; playerId: string; label: string }
  | { id: "own"; kind: "own"; label: string }
  | { id: "miss"; kind: "miss"; label: string };

export interface FormSet {
  playerId: string;
  /** Who or which shots, e.g. "後衛A2" or "ミス". */
  label: string;
  shots: FormShot[];
  /** The shot on the stage. */
  shown: FormShot;
  /** Whether the person picked it; else it is the set's own example. */
  picked: boolean;
  /** What the set's own example is, in words. */
  example: string;
  contactSide: 1 | -1;
  /** The player's hand (`PlayerForm.hand`). */
  hand: 1 | -1 | null;
}

export interface FormStudy {
  strokes: { stroke: FormStroke; count: number }[];
  stroke: FormStroke;
  targets: FormTarget[];
  /** Null when there is nothing to compare with. */
  target: FormTarget | null;
  a: FormSet;
  b: FormSet | null;
  /** The measure the stage points out. */
  measure: FormMeasureId;
  /** The readings say against what: "前衛B1より、…". */
  comparison: FormComparison[];
  /** Shots that are in neither set because their result is not known. */
  unresolved: number;
}

export interface FormChoice {
  stroke: FormStroke | null;
  target: FormTarget["id"] | null;
  a: string | null;
  b: string | null;
  measure: FormMeasureId | null;
}

const oneOf = <T extends string>(values: readonly T[], value: string | null): T | null => ((values as readonly (string | null)[]).includes(value) ? (value as T) : null);

export function readFormChoice(focus: string | null): FormChoice {
  const query = new URLSearchParams(focus ?? "");
  return {
    stroke: oneOf(FORM_STROKES, query.get("stroke")), target: query.get("target") as FormChoice["target"],
    a: query.get("a"), b: query.get("b"), measure: oneOf(FORM_MEASURE_IDS, query.get("measure")),
  };
}

/** The choice after a change. A new stroke drops the shots, and a new target the shots of the comparison. */
export function changeFormChoice(focus: string | null, change: Partial<FormChoice>): string {
  const before = readFormChoice(focus);
  const kept = change.stroke !== undefined ? { ...before, a: null, b: null, measure: null } : change.target !== undefined ? { ...before, a: null, b: null, measure: null } : before;
  const query = new URLSearchParams();
  for (const [key, value] of Object.entries({ ...kept, ...change })) if (value !== null) query.set(key, value);
  return query.toString();
}

function targetsOf(page: AnalysisPage, player: PlayerCard, group: FormGroup): FormTarget[] {
  const others = page.players.filter((other) => other.id !== player.id && groupOf(page, other.id, group.stroke) !== null);
  // The partner first: they play the same end and the same opponents.
  others.sort((a, b) => Number(b.side === player.side) - Number(a.side === player.side));
  const [misses, successes] = [true, false].map((miss) => group.shots.filter((shot) => shot.miss === miss).length);
  return [
    ...others.map((other): FormTarget => ({ id: `player:${other.id}`, kind: "player", playerId: other.id, label: other.name })),
    ...(misses > 0 && successes > 0 ? [{ id: "miss", kind: "miss", label: "成功とミス" } as const] : []),
    ...(group.shots.length > 1 ? [{ id: "own", kind: "own", label: "自分の別の1本" } as const] : []),
  ];
}

function groupOf(page: AnalysisPage, playerId: string, stroke: FormStroke): FormGroup | null {
  return page.byPlayer[playerId].form?.groups.find((group) => group.stroke === stroke) ?? null;
}

function formSet(page: AnalysisPage, playerId: string, label: string, group: FormGroup, shots: FormShot[], picked: string | null, example: { shot: FormShot; text: string }): FormSet {
  const chosen = shots.find(({ shotId }) => shotId === picked) ?? null;
  return {
    playerId, label, shots, shown: chosen ?? example.shot, picked: chosen !== null, example: example.text,
    contactSide: group.contactSide, hand: page.byPlayer[playerId].form!.hand,
  };
}

const TYPICAL = "代表の1本";

/** The measures of the two sets, with words that say against what the first one is read. */
function comparisonOf(stroke: FormStroke, target: FormTarget, a: FormSet, b: FormSet): FormComparison[] {
  // Of successes and misses, a player wants to hear what is different when they miss.
  if (target.kind === "miss") {
    return compareForms(stroke, b.shots, a.shots).map(({ a: miss, b: success, reading, ...rest }) => ({ ...rest, a: success, b: miss, reading: reading && `ミスのときは、${reading}` }));
  }
  const against = (reading: string | null) => reading && `${b.label}より、${reading}`;
  if (target.kind === "player") return compareForms(stroke, a.shots, b.shots).map((entry) => ({ ...entry, reading: against(entry.reading) }));
  // One own shot against another is a comparison of two shots, the others of two tendencies.
  return formMeasures(stroke).map((id) => {
    const [first, second] = [a.shown.values[id] ?? null, b.shown.values[id] ?? null];
    const judged = first !== null && second !== null;
    return {
      id, a: { median: first, count: Number(first !== null) }, b: { median: second, count: Number(second !== null) }, judged,
      reading: judged ? against(formDifference(stroke, id, first, second)) : null,
    };
  });
}

const few = ({ a, b, target }: Pick<FormStudy, "a" | "b" | "target">) => (target === null || target.kind === "own" ? [] : [a, b!].filter(({ shots }) => shots.length < FORM_MIN_SHOTS));

/** What the comparison says as a whole: why it says nothing, or that nothing differs. Null when a measure speaks. */
export function formNote(study: FormStudy): string | null {
  if (study.b === null) return "ほかに同じ球種を打った選手がいないため、比べる相手がありません。";
  const small = few(study);
  if (small.length > 0) return `${small.map(({ label, shots }) => `${label}は${shots.length}本`).join("、")}だけなので、傾向は言えません。1本ずつ見比べてください。`;
  if (study.comparison.some(({ reading }) => reading !== null)) return null;
  const judged = study.comparison.filter((entry) => entry.judged).length;
  if (judged === 0) return "どの項目も、測れた本数が少ないため、違いは言えません。";
  return judged === study.comparison.length ? "はっきりした違いはありません。どの差も、測定のぶれの範囲です。"
    : "比べられた項目には、はっきりした違いはありません。差は、測定のぶれの範囲です。";
}

/** Why one measure of two otherwise large enough sets has no words. */
export function measureNote(study: FormStudy, { a, b, judged }: FormComparison): string | null {
  if (study.b === null || judged || few(study).length > 0) return null;
  const single = study.target?.kind === "own";
  const short = [{ label: study.a.label, count: a.count }, { label: study.b.label, count: b.count }].filter(({ count }) => count < (single ? 1 : FORM_MIN_SHOTS));
  return single ? `${short.map(({ label }) => label).join("と")}は測れていません` : `${short.map(({ label, count }) => `${label}は${count}本`).join("、")}だけなので、違いは言えません`;
}

/** The measure in which the two sets differ most for their size of error; the first one when nothing is told apart. */
function strikingMeasure(stroke: FormStroke, comparison: readonly FormComparison[]): FormMeasureId {
  let best: { id: FormMeasureId; size: number } | null = null;
  for (const { id, a, b, reading } of comparison) {
    if (reading === null) continue;
    const size = Math.abs(a.median! - b.median!) / FORM_GATES[stroke][id]!;
    if (best === null || size > best.size) best = { id, size };
  }
  return best?.id ?? formMeasures(stroke)[0];
}

/** Null when the player has no measured shot. */
export function formStudy(page: AnalysisPage, player: PlayerCard, focus: string | null): FormStudy | null {
  const groups = page.byPlayer[player.id].form?.groups ?? [];
  const choice = readFormChoice(focus);
  const stroke = groups.some((group) => group.stroke === choice.stroke) ? choice.stroke : defaultFormStroke(groups);
  if (stroke === null) return null;
  const group = groups.find((candidate) => candidate.stroke === stroke)!;
  const targets = targetsOf(page, player, group);
  const wellMeasured = targets.find((target) => target.kind === "player" && groupOf(page, target.playerId, stroke)!.shots.length >= FORM_MIN_SHOTS);
  const target = targets.find(({ id }) => id === choice.target) ?? wellMeasured ?? targets[0] ?? null;

  const own = group.shots;
  const typical = (shots: readonly FormShot[]) => ({ shot: typicalForm(stroke, shots)!, text: TYPICAL });
  const pick = (label: string, shots: FormShot[], picked: string | null) => formSet(page, player.id, label, group, shots, picked, typical(shots));
  let a: FormSet;
  let b: FormSet | null = null;
  if (target?.kind === "miss") {
    a = pick("成功", own.filter(({ miss }) => miss === false), choice.a);
    b = pick("ミス", own.filter(({ miss }) => miss === true), choice.b);
  } else {
    a = pick(player.name, own, choice.a);
    if (target?.kind === "player") {
      const other = groupOf(page, target.playerId, stroke)!;
      b = formSet(page, target.playerId, target.label, other, other.shots, choice.b, typical(other.shots));
    } else if (target?.kind === "own") {
      const rest = own.filter(({ shotId }) => shotId !== a.shown.shotId);
      b = formSet(page, player.id, "別の1本", group, rest, choice.b, { shot: unusualForm(stroke, own, a.shown)!, text: "いちばん違う1本" });
    }
  }

  const comparison = target === null || b === null ? compareForms(stroke, a.shots, []) : comparisonOf(stroke, target, a, b);
  const measures = formMeasures(stroke);
  return {
    strokes: groups.map(({ stroke: id, shots }) => ({ stroke: id, count: shots.length })),
    stroke, targets, target, a, b, comparison,
    measure: choice.measure !== null && measures.includes(choice.measure) ? choice.measure : strikingMeasure(stroke, comparison),
    unresolved: target?.kind === "miss" ? own.filter(({ miss }) => miss === null).length : 0,
  };
}
