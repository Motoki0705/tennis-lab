/**
 * 「今日の3つ」 of one player: at most one 強み, one 課題 and one 次の練習,
 * each citing one number of the player and pointing at the section it comes
 * from. Each slot takes the first rule below that fires; a slot without one
 * is left out. A rule reads only shares of ten items or more (and counts
 * among ten lost points or more), so no card rests on a handful of shots.
 *
 * 強み
 *   S1 1stサーブの確率 ≥ 70%
 *   S2 サーブ時の得点率 ≥ 60%
 *   S3 レシーブミス率 ≤ 10%
 *   S4 ショット表で最もミス率の低い欄 ≤ 15%
 * 課題
 *   I1 ショット表で最もミス率の高い欄 ≥ 30%
 *   I2 「ミスが多い配置」のミス率が全体より 10 ポイント以上高い（配置と打球）
 *   I3 重要ポイントで自分のミスで終わった割合が通常より 10 ポイント以上高い
 *   I4 失点のうち自分のミス ≥ 35%
 *   I5 1stサーブの確率 < 60%
 *   I6 レシーブミス率 ≥ 20%
 * 次の練習
 *   P1 自分のミスで最も多い種類が 3点以上で、自分のミスの 40% 以上
 *   P2 コースが偏る配置がある（配置と打球）
 */
import type { AnalysisStroke, ContactZone } from "@/lib/contract/types";
import { ZONE_LABEL } from "@/lib/contract/shot-analysis";
import { STROKE_LABEL } from "@/lib/format";
import { COURSE_LABEL, formationKeyText, formationLabels, type FormationAnalysis } from "./formation";
import type { KeyNumberId, KeyNumberValue } from "./key-numbers";
import { OWN_ERROR_LABEL, type OwnErrorKind } from "./point-finish";
import type { Pressure } from "./pressure";
import type { ImplementedSectionId } from "./sections";
import type { ShotGrid } from "./shot-grid";
import { shareText, SMALL_SAMPLE, type Share } from "./small-sample";

export type InsightTone = "strength" | "issue" | "practice";

export interface PlayerInsight {
  tone: InsightTone;
  /** The rule that fired, e.g. "S1". */
  rule: string;
  title: string;
  /** The cited number, e.g. "81%（16本中13本）". */
  figure: string;
  section: ImplementedSectionId;
  /** Points or shots to open in the drawer, or null for the section alone. */
  items: { pointId: string; shotId: string | null }[] | null;
}

export interface InsightInput {
  keyNumbers: Record<KeyNumberId, KeyNumberValue | null>;
  losses: { lost: number | null; kinds: { kind: OwnErrorKind; pointIds: string[] }[] };
  grid: ShotGrid | null;
  formation: FormationAnalysis | null;
  pressure: Pressure;
}

const PRACTICE: Record<OwnErrorKind, string> = {
  net_error: "ネットの高いところを越す打点と軌道",
  out_long: "深さを抑えてコートに収める",
  out_wide: "サイドラインの内側を狙う",
  out_both: "コースと深さを抑えて入れる",
  double_fault: "2ndサーブを確実に入れる",
};

const large = (share: Share | null | undefined): share is Share => share != null && share.n >= SMALL_SAMPLE;
// Thresholds compare counts in integers, so 7 of 10 is exactly 70%.
const atLeast = ({ n, m }: Share, percent: number) => 100 * m >= percent * n;
const below = (share: Share, percent: number) => !atLeast(share, percent);
const atMost = ({ n, m }: Share, percent: number) => 100 * m <= percent * n;
/** `a` is at least `points` percentage points above `b`. */
const above = (a: Share, b: Share, points: number) => 100 * (a.m * b.n - b.m * a.n) >= points * a.n * b.n;
const rate = ({ n, m }: Share) => m / n;

/** "81%（16本中13本）". */
function figure(share: Share, unit: "本" | "点"): string {
  const text = shareText(share, unit);
  if (text === null || text.kind !== "percent") throw new Error(`A card needs ten ${unit} or more, got ${share.n}.`);
  return `${text.text}（${share.n}${unit}中${share.m}${unit}）`;
}

function cellName(stroke: AnalysisStroke, zone: ContactZone): string {
  return `${STROKE_LABEL[stroke]}（${ZONE_LABEL[zone]}）`;
}

function gridCells(grid: ShotGrid | null) {
  return (grid?.rows.flatMap(({ cells }) => cells) ?? []).filter((cell) => cell.n >= SMALL_SAMPLE);
}

function cellItems(cell: { shots: { pointId: string | null; shotId: string }[] }) {
  return cell.shots.flatMap(({ pointId, shotId }) => (pointId === null ? [] : [{ pointId, shotId }]));
}

function formationItems(formation: FormationAnalysis, key: string) {
  const group = formation.groups.find((g) => formationKeyText(g.key) === key)!;
  return { group, items: group.shots.flatMap(({ pointId, shotId }) => (pointId === null ? [] : [{ pointId, shotId }])) };
}

function strength({ keyNumbers: k, grid }: InsightInput): PlayerInsight | null {
  const first = k.first_serve_in;
  if (large(first) && atLeast(first, 70)) return { tone: "strength", rule: "S1", title: "1stサーブが安定して入っている", figure: figure(first, "本"), section: "key-numbers", items: null };
  const won = k.serve_points_won;
  if (large(won) && atLeast(won, 60)) return { tone: "strength", rule: "S2", title: "自分のサーブのポイントを取れている", figure: figure(won, "点"), section: "key-numbers", items: null };
  const ret = k.return_miss;
  if (large(ret) && atMost(ret, 10)) return { tone: "strength", rule: "S3", title: "レシーブをほとんど返せている", figure: `ミス${figure(ret, "本")}`, section: "key-numbers", items: null };
  const best = gridCells(grid).sort((a, b) => rate(a) - rate(b))[0];
  if (best && atMost(best, 15)) {
    return { tone: "strength", rule: "S4", title: `${cellName(best.stroke, best.zone)}が安定している`, figure: `ミス${figure(best, "本")}`, section: "shots", items: cellItems(best) };
  }
  return null;
}

function issue({ keyNumbers: k, grid, formation, pressure }: InsightInput): PlayerInsight | null {
  const worst = gridCells(grid).sort((a, b) => rate(b) - rate(a))[0];
  if (worst && atLeast(worst, 30)) {
    return { tone: "issue", rule: "I1", title: `${cellName(worst.stroke, worst.zone)}のミスが多い`, figure: `ミス${figure(worst, "本")}`, section: "shots", items: cellItems(worst) };
  }
  const marked = formation?.mostMisses ? formationItems(formation, formation.mostMisses) : null;
  if (marked && above(marked.group.miss, formation!.overallMiss, 10)) {
    const { group, items } = marked;
    const labels = formationLabels(group.key);
    return { tone: "issue", rule: "I2", title: `相手が${labels.opponent}のときミスが多い`, figure: `ミス${figure(group.miss, "本")}`, section: "formation", items };
  }
  const { important, normal } = pressure.ownErrors;
  if (large(important) && large(normal) && above(important, normal, 10)) {
    return { tone: "issue", rule: "I3", title: "重要ポイントで自分のミスが増える", figure: figure(important, "点"), section: "pressure", items: important.pointIds.map((pointId) => ({ pointId, shotId: null })) };
  }
  const own = k.own_error_share;
  if (large(own) && atLeast(own, 35)) return { tone: "issue", rule: "I4", title: "失点の多くが自分のミス", figure: figure(own, "点"), section: "losses", items: null };
  const first = k.first_serve_in;
  if (large(first) && below(first, 60)) return { tone: "issue", rule: "I5", title: "1stサーブが入りにくい", figure: figure(first, "本"), section: "key-numbers", items: null };
  const ret = k.return_miss;
  if (large(ret) && atLeast(ret, 20)) return { tone: "issue", rule: "I6", title: "レシーブのミスが多い", figure: `ミス${figure(ret, "本")}`, section: "key-numbers", items: null };
  return null;
}

function practice({ losses, formation }: InsightInput): PlayerInsight | null {
  const total = losses.kinds.reduce((sum, { pointIds }) => sum + pointIds.length, 0);
  const top = [...losses.kinds].sort((a, b) => b.pointIds.length - a.pointIds.length)[0];
  if (losses.lost !== null && losses.lost >= SMALL_SAMPLE && top && top.pointIds.length >= 3 && atLeast({ n: total, m: top.pointIds.length }, 40)) {
    const label = OWN_ERROR_LABEL[top.kind];
    return {
      tone: "practice", rule: "P1", title: `${label}のミスを減らす：${PRACTICE[top.kind]}`,
      figure: `${label} ${top.pointIds.length}点（自分のミス${total}点中）`, section: "losses",
      items: top.pointIds.map((pointId) => ({ pointId, shotId: null })),
    };
  }
  if (formation?.courseSkew) {
    const { key, course, share } = formation.courseSkew;
    const { group, items } = formationItems(formation, key);
    return {
      tone: "practice", rule: "P2", title: `相手が${formationLabels(group.key).opponent}のとき、${COURSE_LABEL[course]}以外のコースも混ぜる`,
      figure: `${COURSE_LABEL[course]} ${figure(share, "本")}`, section: "formation", items,
    };
  }
  return null;
}

export function playerInsights(input: InsightInput): PlayerInsight[] {
  return [strength(input), issue(input), practice(input)].filter((card): card is PlayerInsight => card !== null);
}
