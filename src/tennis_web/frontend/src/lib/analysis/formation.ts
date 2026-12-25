/**
 * The arrangement of the four players when the selected player hits, and how
 * the player's shots went in each arrangement.
 *
 * Population: the player's non-serve `/shots` rows (attributed by
 * `practicalShotPopulation`) that have a valid `shot_contact` position for
 * all four players (`/positions`, joined on `shotId`): a position, a side and
 * a player, two players per side, the hitter among them. Any other shot is
 * 「配置不明」 and only counted.
 *
 * Hitter frame: the court (`court_pair_a_negative_y`) is flipped in Y so the
 * hitter's pair is at negative Y (net at 0), and mirrored in X so the hitter
 * stands at X ≥ 0. The same transform applies to all four players and the
 * landing, so ストレート is X > +1.83 m and クロス is X < −1.83 m.
 *
 * - A player is 前 when |Y| < 6.40 m (inside the service line), else 後.
 * - A pair is 「2人とも前」 (2 前), 「雁行陣」 (1 前) or 「2人とも後ろ」 (0 前).
 * - When the opponents play 雁行陣, their front player's X splits them into
 *   ストレート側 (X > +1.83), クロス側 (X < −1.83) and センター.
 * - Course: a net error is 「ネット」; a landing gives the lateral class
 *   (same thirds) and 深い when |Y| > 6.40; an out landing keeps its class and
 *   is marked out; a shot without a landing has an unknown course.
 * - A shot is a miss by `practicalOutcome`, as in the shot table.
 *
 * Marks (each on at most one arrangement, ties to the one with more shots):
 * 「ミスが多い配置」 is the highest miss rate among arrangements with ten
 * shots of known result or more, when it is at least 10 points above the
 * player's overall miss rate; 「〇〇が多い配置」 is the largest excess of one course's share over
 * the player's overall share of it, among arrangements with ten landings or
 * more, when the excess is at least 15 points.
 */
import { practicalOutcomeGroup, practicalShotPopulation } from "@/lib/contract/shot-analysis";
import type { PlayerPosition, ShotAnalysisRow, SideId } from "@/lib/contract/types";
import { landingCall } from "./placement";
import { pointsAbove, SMALL_SAMPLE, type Share } from "./small-sample";

/** Distance from the net to the service line. */
export const SERVICE_LINE_M = 6.4;
/** A third of the doubles width (10.97 m / 3 ≈ 3.66 m), measured from the centre line. */
export const LANE_M = 1.83;
/** A course share must exceed the player's overall share by this many percentage points to mark an arrangement. */
export const COURSE_SKEW_MIN_POINTS = 15;
/** A miss rate must exceed the player's overall rate by this many percentage points to mark an arrangement (badge and 今日の3つ). */
export const MISS_MARK_MIN_POINTS = 10;

export const PAIR_FORMATIONS = ["both_front", "staggered", "both_back"] as const;
export type PairFormation = (typeof PAIR_FORMATIONS)[number];
export const LATERALS = ["straight", "center", "cross"] as const;
export type Lateral = (typeof LATERALS)[number];

export const PAIR_FORMATION_LABEL: Record<PairFormation, string> = {
  both_front: "2人とも前",
  staggered: "雁行陣",
  both_back: "2人とも後ろ",
};
export const OPPONENT_FRONT_LABEL: Record<Lateral, string> = {
  straight: "前衛ストレート側",
  center: "前衛センター",
  cross: "前衛クロス側",
};
export const COURSE_LABEL: Record<Lateral, string> = { straight: "ストレート", center: "センター", cross: "クロス" };

export interface FramePoint {
  x: number;
  y: number;
}

/** The transform into the hitter frame. */
export function hitterFrame(hitterSide: SideId, hitter: FramePoint): (point: FramePoint) => FramePoint {
  const sy = hitterSide === "A" ? 1 : -1;
  const sx = hitter.x < 0 ? -1 : 1;
  return ({ x, y }) => ({ x: sx * x, y: sy * y });
}

export function isFront(point: FramePoint): boolean {
  return Math.abs(point.y) < SERVICE_LINE_M;
}

export function pairFormation(players: readonly [FramePoint, FramePoint]): PairFormation {
  const front = players.filter(isFront).length;
  return front === 2 ? "both_front" : front === 1 ? "staggered" : "both_back";
}

export function lateralOf(x: number): Lateral {
  return x > LANE_M ? "straight" : x < -LANE_M ? "cross" : "center";
}

export type Course =
  | { kind: "landed"; lateral: Lateral; deep: boolean; out: boolean }
  | { kind: "net" }
  | { kind: "unknown" };

export function courseOf(row: Pick<ShotAnalysisRow, "role" | "landing" | "practicalOutcome">, frame: (point: FramePoint) => FramePoint): Course {
  const result = row.practicalOutcome?.result ?? null;
  if (result === "net_error") return { kind: "net" };
  if (row.landing === null) return { kind: "unknown" };
  const { x, y } = frame(row.landing);
  return { kind: "landed", lateral: lateralOf(x), deep: Math.abs(y) > SERVICE_LINE_M, out: landingCall(row.role, row.landing.practicalCall, result) === "out" };
}

export interface FormationKey {
  own: PairFormation;
  opponent: PairFormation;
  /** Where the opponents' front player stands; only for opponents in 雁行陣. */
  opponentFront: Lateral | null;
}

export function formationKeyText({ own, opponent, opponentFront }: FormationKey): string {
  return `${own}|${opponent}|${opponentFront ?? "-"}`;
}

/** 「相手: 雁行陣・前衛ストレート側」 and the like. */
export function formationLabels({ own, opponent, opponentFront }: FormationKey): { own: string; opponent: string } {
  return {
    own: PAIR_FORMATION_LABEL[own],
    opponent: opponentFront === null ? PAIR_FORMATION_LABEL[opponent] : `${PAIR_FORMATION_LABEL[opponent]}・${OPPONENT_FRONT_LABEL[opponentFront]}`,
  };
}

/** The four players in the hitter frame: the hitter, the partner and the two opponents (front player first). */
export interface Arrangement {
  hitter: FramePoint;
  partner: FramePoint;
  opponents: [FramePoint, FramePoint];
}

export interface FormationShot {
  shotId: string;
  pointId: string | null;
  /** null: the result is not known. */
  miss: boolean | null;
  course: Course;
  /** The hitter stood at court x < 0, so the hitter frame turns the court over for this shot. */
  mirrored: boolean;
}

export interface FormationGroup {
  key: FormationKey;
  shots: FormationShot[];
  /** Misses among the shots with a known result. */
  miss: Share;
  /** Shots with a landing, by lateral class. */
  courses: Record<Lateral, number>;
  landed: number;
  net: number;
  unknownCourse: number;
  /** Median position of each player over the group's shots. */
  median: Arrangement;
}

export interface FormationAnalysis {
  /** Most shots first. */
  groups: FormationGroup[];
  /** Misses over all shots of the population. */
  overallMiss: Share;
  overallCourses: Record<Lateral, number>;
  overallLanded: number;
  /** The group with the highest miss rate (n ≥ 10), when it is at least 10 points above the overall rate. */
  mostMisses: string | null;
  /** The group whose share of one course exceeds the overall share the most (n ≥ 10 landings, by ≥ 15 points). */
  courseSkew: { key: string; course: Lateral; share: Share } | null;
  /** The player's shots without four valid positions at contact. */
  unknownArrangement: number;
  estimated: boolean;
}

const validPosition = (row: PlayerPosition): row is PlayerPosition & { position: FramePoint; side: SideId; playerId: string } =>
  row.position !== null && row.side !== null && row.playerId !== null;

/** The four players at contact, or null when the positions do not identify all four. */
export function arrangementAt(rows: readonly PlayerPosition[], hitterId: string): {
  side: SideId; key: FormationKey; arrangement: Arrangement; frame: (point: FramePoint) => FramePoint; mirrored: boolean;
} | null {
  const valid = rows.filter(validPosition);
  if (valid.length !== 4 || new Set(valid.map(({ playerId }) => playerId)).size !== 4) return null;
  const hitter = valid.find(({ playerId }) => playerId === hitterId);
  if (!hitter) return null;
  const partners = valid.filter((row) => row !== hitter && row.side === hitter.side);
  const opponents = valid.filter((row) => row.side !== hitter.side);
  if (partners.length !== 1 || opponents.length !== 2) return null;
  const frame = hitterFrame(hitter.side, hitter.position);
  const [a, b] = opponents.map((row) => frame(row.position));
  const opponent = pairFormation([a, b]);
  // The front player first; two players at the same depth class right side first.
  const ordered: [FramePoint, FramePoint] = opponent === "staggered"
    ? (isFront(a) ? [a, b] : [b, a])
    : (a.x >= b.x ? [a, b] : [b, a]);
  const partner = frame(partners[0].position);
  const self = frame(hitter.position);
  return {
    side: hitter.side,
    key: { own: pairFormation([self, partner]), opponent, opponentFront: opponent === "staggered" ? lateralOf(ordered[0].x) : null },
    arrangement: { hitter: self, partner, opponents: ordered },
    frame, mirrored: hitter.position.x < 0,
  };
}

function median(values: number[]): number {
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
}

function medianPoint(points: FramePoint[]): FramePoint {
  return { x: median(points.map(({ x }) => x)), y: median(points.map(({ y }) => y)) };
}

const KEY_ORDER = PAIR_FORMATIONS.flatMap((own) => PAIR_FORMATIONS.flatMap((opponent) =>
  (opponent === "staggered" ? LATERALS : [null]).map((opponentFront) => formationKeyText({ own, opponent, opponentFront }))));

function emptyCourses(): Record<Lateral, number> {
  return { straight: 0, center: 0, cross: 0 };
}

export function formationAnalysis(shotRows: readonly ShotAnalysisRow[], positions: readonly PlayerPosition[], playerId: string): FormationAnalysis {
  const atContact = new Map<string, PlayerPosition[]>();
  for (const row of positions) {
    if (row.phase !== "shot_contact" || row.shotId === null) continue;
    atContact.set(row.shotId, [...(atContact.get(row.shotId) ?? []), row]);
  }
  const groups = new Map<string, FormationGroup>();
  // Arrangements stay here for the medians; the page carries only the medians.
  const arrangements = new Map<string, Arrangement[]>();
  let unknownArrangement = 0;
  let estimated = false;
  for (const row of shotRows) {
    const population = practicalShotPopulation(row);
    if (population?.playerId !== playerId || row.role === "serve") continue;
    const found = arrangementAt(atContact.get(row.id) ?? [], playerId);
    if (found === null) {
      unknownArrangement++;
      continue;
    }
    if (population.side !== null && population.side !== found.side) {
      throw new Error(`Shot ${row.id} puts ${playerId} on side ${population.side}, its positions on side ${found.side}.`);
    }
    const group = practicalOutcomeGroup(row.practicalOutcome);
    const shot: FormationShot = {
      shotId: row.id, pointId: row.pointId,
      miss: group === "unresolved" ? null : group === "miss",
      course: courseOf(row, found.frame), mirrored: found.mirrored,
    };
    estimated ||= (row.practicalOutcome?.sources.length ?? 0) > 0 || row.landing?.source === "estimated" || (row.landing?.practicalSources.length ?? 0) > 0;
    const text = formationKeyText(found.key);
    const entry = groups.get(text) ?? {
      key: found.key, shots: [], miss: { n: 0, m: 0 }, courses: emptyCourses(), landed: 0, net: 0, unknownCourse: 0,
      median: found.arrangement,
    };
    entry.shots.push(shot);
    arrangements.set(text, [...(arrangements.get(text) ?? []), found.arrangement]);
    if (shot.miss !== null) {
      entry.miss.n++;
      entry.miss.m += Number(shot.miss);
    }
    if (shot.course.kind === "landed") {
      entry.courses[shot.course.lateral]++;
      entry.landed++;
    } else if (shot.course.kind === "net") entry.net++;
    else entry.unknownCourse++;
    groups.set(text, entry);
  }
  const sorted = [...groups.entries()]
    .sort(([a, ga], [b, gb]) => gb.shots.length - ga.shots.length || KEY_ORDER.indexOf(a) - KEY_ORDER.indexOf(b))
    .map(([text, group]) => {
      const all = arrangements.get(text)!;
      return {
        ...group,
        median: {
          hitter: medianPoint(all.map(({ hitter }) => hitter)),
          partner: medianPoint(all.map(({ partner }) => partner)),
          opponents: [medianPoint(all.map(({ opponents }) => opponents[0])), medianPoint(all.map(({ opponents }) => opponents[1]))] as [FramePoint, FramePoint],
        },
      };
    });
  const overallMiss = sorted.reduce((sum, { miss }) => ({ n: sum.n + miss.n, m: sum.m + miss.m }), { n: 0, m: 0 });
  const overallCourses = emptyCourses();
  for (const group of sorted) for (const lateral of LATERALS) overallCourses[lateral] += group.courses[lateral];
  const overallLanded = sorted.reduce((sum, { landed }) => sum + landed, 0);

  let mostMisses: string | null = null;
  let worst = -Infinity;
  for (const group of sorted) {
    if (group.miss.n < SMALL_SAMPLE || !pointsAbove(group.miss, overallMiss, MISS_MARK_MIN_POINTS)) continue;
    const rate = group.miss.m / group.miss.n;
    if (rate > worst) {
      worst = rate;
      mostMisses = formationKeyText(group.key);
    }
  }
  let courseSkew: FormationAnalysis["courseSkew"] = null;
  let skew = -Infinity;
  for (const group of sorted) {
    if (group.landed < SMALL_SAMPLE || overallLanded === 0) continue;
    for (const lateral of LATERALS) {
      const diff = group.courses[lateral] / group.landed - overallCourses[lateral] / overallLanded;
      // Compared in integers, so a share exactly 15 points above counts.
      const enough = 100 * (group.courses[lateral] * overallLanded - overallCourses[lateral] * group.landed) >= COURSE_SKEW_MIN_POINTS * group.landed * overallLanded;
      if (enough && diff > skew) {
        skew = diff;
        courseSkew = { key: formationKeyText(group.key), course: lateral, share: { n: group.landed, m: group.courses[lateral] } };
      }
    }
  }
  return { groups: sorted, overallMiss, overallCourses, overallLanded, mostMisses, courseSkew, unknownArrangement, estimated };
}
