/**
 * The scene of each section: the shots behind its numbers. A scene is a pure
 * reading of the page's data, so it can never show a shot the section does not
 * count. Its counts are the shots that can be drawn, which its note says.
 */
import { COURSE_LABEL, formationKeyText, formationLabels, LANE_M, LATERALS } from "@/lib/analysis/formation";
import { KEY_NUMBERS, type KeyNumberId } from "@/lib/analysis/key-numbers";
import type { AnalysisPage, PointView, ShotView } from "@/lib/analysis/page-model";
import { DEPTH_ZONES } from "@/lib/analysis/placement";
import type { PlayerCard } from "@/lib/analysis/players";
import { OWN_ERROR_KINDS, OWN_ERROR_LABEL } from "@/lib/analysis/point-finish";
import { type Importance, IMPORTANCE_LABEL, IMPORTANCES } from "@/lib/analysis/pressure";
import { chosenPart } from "@/lib/analysis/section-parts";
import type { SectionId } from "@/lib/analysis/sections";
import { SERVE_SIDE_LABEL } from "@/lib/analysis/serves";
import { cellKey } from "@/lib/analysis/shot-grid";
import { type Share, shareText } from "@/lib/analysis/small-sample";
import { SERVE_SIDES } from "@/lib/contract/serve-analysis";
import { CONTACT_ZONES, ZONE_LABEL, ZONE_RANGE } from "@/lib/contract/shot-analysis";
import type { SideId } from "@/lib/contract/types";
import { COURT, DEPTH_LABEL, depthZone } from "@/lib/court/geometry";
import { STROKE_LABEL } from "@/lib/format";

import type { Box } from "./camera";
import { DEPTH_COLOR, ERROR_COLOR, OUTCOME_COLOR, PAIR_COLOR } from "./palette";
import { type FloorZone, type SceneShot, type SceneTone, type ShotScene, typicalShot } from "./scene";

/** The sections whose numbers are shots of the player. The others leave the stage to the point being watched. */
export const SHOT_SECTIONS = ["key-numbers", "losses", "shots", "formation", "pressure", "serve", "placement"] as const satisfies readonly SectionId[];
export type ShotSectionId = (typeof SHOT_SECTIONS)[number];

export function isShotSection(id: SectionId): id is ShotSectionId {
  return (SHOT_SECTIONS as readonly string[]).includes(id);
}

interface Found {
  shot: ShotView;
  point: PointView;
}

const indexes = new WeakMap<AnalysisPage, Map<string, Found>>();

function shotIndex(page: AnalysisPage): Map<string, Found> {
  let index = indexes.get(page);
  if (!index) {
    index = new Map(page.points.flatMap((point) => point.shots.map((shot) => [shot.id, { shot, point }] as const)));
    indexes.set(page, index);
  }
  return index;
}

/** Something of the shot can be drawn. */
const drawable = ({ flight, contact, landing }: SceneShot) => flight !== null || contact !== null || landing !== null;

function sceneShot(page: AnalysisPage, { shot, point }: Found, tone: string): SceneShot {
  const speed = shot.speedKmh === null ? "" : ` ${shot.speedKmh} km/h`;
  return {
    shotId: shot.id,
    pointId: point.id,
    tone,
    flight: page.flights[shot.id] ?? null,
    contact: shot.contact && shot.contact.z !== null ? [shot.contact.x, shot.contact.y, shot.contact.z] : null,
    landing: shot.landing && { x: shot.landing.x, y: shot.landing.y, call: shot.landing.call },
    label: `${shot.label}${speed} · ${shot.result}`,
  };
}

type ToneSpec = Omit<SceneTone, "count">;
const OUTCOMES: ToneSpec[] = [
  { id: "miss", label: "ミス", color: OUTCOME_COLOR.miss },
  { id: "success", label: "成功", color: OUTCOME_COLOR.success },
  { id: "unknown", label: "結果不明", color: OUTCOME_COLOR.unknown },
];
/** The same, where the misses are the subject. */
const MISSES: ToneSpec[] = OUTCOMES.map((tone) => ({ ...tone, quiet: tone.id !== "miss" }));
const outcome = (miss: boolean | null) => (miss === null ? "unknown" : miss ? "miss" : "success");

/** Turns a place written for a player hitting towards +y to the player's own end. */
const spot = (side: SideId, x: number, y: number): readonly [number, number] => (side === "A" ? [x, y] : [-x, -y]);
/** The same for a rectangle. */
function onCourt(side: SideId, { minX, maxX, minY, maxY }: FloorZone["rect"]): FloorZone["rect"] {
  return side === "A" ? { minX, maxX, minY, maxY } : { minX: -maxX, maxX: -minX, minY: -maxY, maxY: -minY };
}

function build(page: AnalysisPage, side: SideId, options: {
  id: string;
  title: string;
  found: readonly { at: Found; tone: string }[];
  tones: readonly ToneSpec[];
  /** How many the section counts: those without a place on the court, or without a shot at all, are said in the note. */
  counted: number;
  /** Why some of them cannot be drawn. */
  absent?: string;
  zones?: FloorZone[];
  marks?: ShotScene["marks"];
  view?: ShotScene["view"];
  box?: Box | null;
  raised?: boolean;
  note?: string | null;
}): ShotScene {
  const shots = options.found.map(({ at, tone }) => sceneShot(page, at, tone)).filter(drawable);
  const missing = options.counted - shots.length;
  const drawn = options.counted === 0 ? "あてはまる打球はありません。"
    : missing === 0 ? null
    : `${shots.length > 0 ? `位置を測れた${shots.length}本。ほかの` : ""}${missing}本は${options.absent ?? "位置がわかりません"}。`;
  // The players stand in a shot of the ones the scene is about, not of the quiet ones behind them.
  const quiet = new Set(options.tones.filter((tone) => tone.quiet).map(({ id }) => id));
  return {
    id: options.id,
    title: options.title,
    note: [options.note ?? null, drawn].filter(Boolean).join(" ") || null,
    side,
    view: options.view ?? "behind",
    box: options.box ?? null,
    raised: options.raised ?? false,
    tones: options.tones.map((tone) => ({ ...tone, count: shots.filter((shot) => shot.tone === tone.id).length })).filter(({ count }) => count > 0),
    shots,
    zones: options.zones ?? [],
    marks: options.marks ?? "landing",
    stillShotId: typicalShot(shots.filter(({ tone }) => !quiet.has(tone))) ?? typicalShot(shots),
  };
}

const text = (share: Share, unit: "本" | "点" = "本") => shareText(share, unit)?.text ?? null;

/**
 * The shot that ended each point: its last one. With a player, the points are
 * the ones they ended, so a last shot of an unknown hitter is theirs, and the
 * shot of someone else means that theirs is not listed.
 */
function endings(page: AnalysisPage, pointIds: readonly string[], playerId: string | null): Found[] {
  const points = new Map(page.points.map((point) => [point.id, point]));
  return pointIds.flatMap((id) => {
    const point = points.get(id)!;
    const shot = point.shots.at(-1);
    return shot && (playerId === null || shot.hitterId === null || shot.hitterId === playerId) ? [{ shot, point }] : [];
  });
}

const OWN_ERRORS_TITLE = "自分のミスで終わった球";

function losses(page: AnalysisPage, player: PlayerCard, side: SideId, part: string | null): ShotScene {
  const { kinds } = page.byPlayer[player.id].losses;
  const chosen = kinds.find(({ kind }) => kind === part) ?? null;
  const shown = chosen ? [chosen] : kinds;
  const found = shown.flatMap(({ kind, pointIds }) => endings(page, pointIds, player.id).map((at) => ({ at, tone: kind })));
  return build(page, side, {
    id: `losses:${player.id}:${part ?? "all"}`,
    title: chosen === null ? OWN_ERRORS_TITLE : chosen.kind === "double_fault" ? OWN_ERROR_LABEL.double_fault : `${OWN_ERROR_LABEL[chosen.kind]}のミス`,
    found, counted: shown.reduce((sum, { pointIds }) => sum + pointIds.length, 0),
    tones: OWN_ERROR_KINDS.map((kind) => ({ id: kind, label: OWN_ERROR_LABEL[kind], color: ERROR_COLOR[kind] })),
  });
}

/** How far behind the baseline and beside the court the contact zones are drawn. */
const BEHIND_M = 3.4;
/** From the left sideline to the middle of the numbers written along it. */
const MARGIN_M = 1.35;

function shots(page: AnalysisPage, player: PlayerCard, side: SideId, part: string | null): ShotScene | null {
  const grid = page.byPlayer[player.id].grid;
  if (grid === null) return null;
  const index = shotIndex(page);
  const cells = grid.rows.flatMap(({ cells }) => cells).filter(({ n }) => n > 0);
  const chosen = cells.find((cell) => cellKey(cell) === part) ?? null;
  const shown = chosen ? [chosen] : cells;
  const all = shown.flatMap((cell) => cell.shots);
  const found = all.flatMap(({ shotId, miss }) => {
    const at = index.get(shotId);
    return at ? [{ at, tone: outcome(miss) }] : [];
  });
  const zones = CONTACT_ZONES.flatMap((zone): FloorZone[] => {
    const own = cells.filter((cell) => cell.zone === zone && (chosen === null || cell.stroke === chosen.stroke));
    const share = own.reduce((sum, { n, m }) => ({ n: sum.n + n, m: sum.m + m }), { n: 0, m: 0 });
    if (share.n === 0) return [];
    const { from, to } = ZONE_RANGE[zone];
    const wide = COURT.doublesHalfWidth;
    return [{
      id: zone, title: ZONE_LABEL[zone], value: `ミス ${text(share)}`, color: OUTCOME_COLOR.miss,
      strength: Math.min(1, share.m / share.n / 0.5), marked: chosen?.zone === zone,
      rect: onCourt(side, { minX: -wide, maxX: wide, minY: -Math.min(to, COURT.halfLength + BEHIND_M), maxY: -from }),
      // Along the left sideline, where the fewest balls are met.
      at: spot(side, -wide + MARGIN_M, -(from + Math.min(to, COURT.halfLength + BEHIND_M)) / 2),
    }];
  });
  return build(page, side, {
    id: `shots:${player.id}:${part ?? "all"}`,
    title: chosen ? `${ZONE_LABEL[chosen.zone]}の${STROKE_LABEL[chosen.stroke]}` : "打った場所と結果",
    found, counted: all.length, tones: chosen ? OUTCOMES : MISSES, zones, marks: "contact",
    box: courtPart(side, -COURT.halfLength - BEHIND_M, COURT.halfLength),
  });
}

function serveBox(side: SideId, serveSide: "deuce" | "ad"): FloorZone["rect"] {
  const { singlesHalfWidth: w, serviceLineFromNet: l } = COURT;
  // A server facing +y stands on the right for deuce and serves across to the left box.
  return onCourt(side, serveSide === "deuce" ? { minX: -w, maxX: 0, minY: 0, maxY: l } : { minX: 0, maxX: w, minY: 0, maxY: l });
}

/** The whole width of the court between two distances past the net, seen from the player's end. */
function courtPart(side: SideId, from: number, to: number): Box {
  const { minX, maxX, minY, maxY } = onCourt(side, { minX: -COURT.doublesHalfWidth - 0.5, maxX: COURT.doublesHalfWidth + 0.5, minY: from, maxY: to });
  return { min: [minX, minY, 0], max: [maxX, maxY, 1.2] };
}

const SERVE_TONES: ToneSpec[] = [
  { id: "miss", label: "フォルト", color: OUTCOME_COLOR.miss },
  { id: "success", label: "入った", color: OUTCOME_COLOR.success },
  { id: "unknown", label: "結果不明", color: OUTCOME_COLOR.unknown },
];

/** The player's serves as the serve numbers read them, lets left out; those from one side of the court, or all. */
export function servesOf(page: AnalysisPage, playerId: string, serveSide: string | null = null): Found[] {
  return page.points.flatMap((point) => point.shots.flatMap((shot) => (
    shot.serve?.playerId === playerId && (serveSide === null || shot.serve.side === serveSide) ? [{ shot, point }] : [])));
}

function serve(page: AnalysisPage, player: PlayerCard, side: SideId, part: string | null): ShotScene {
  const { sides, hits } = page.byPlayer[player.id].serve;
  const chosen = SERVE_SIDES.find((id) => id === part) ?? null;
  return build(page, side, {
    id: `serve:${player.id}:${part ?? "all"}`,
    title: chosen ? `${SERVE_SIDE_LABEL[chosen]}サイドのサーブ` : "サーブの軌道",
    found: servesOf(page, player.id, chosen).map((at) => ({ at, tone: outcome(at.shot.miss) })), tones: SERVE_TONES,
    counted: chosen ? hits[chosen] : hits.deuce + hits.ad + hits.unknown,
    // From the server behind the baseline to the receiver behind the other.
    box: courtPart(side, -COURT.halfLength - 2, COURT.halfLength + 1),
    zones: SERVE_SIDES.flatMap((id): FloorZone[] => {
      const value = text(sides[id].firstIn);
      return value === null ? [] : [{ id, title: `${SERVE_SIDE_LABEL[id]} 1st`, value, color: OUTCOME_COLOR.success, strength: chosen === null || chosen === id ? 0.4 : 0.05, marked: chosen === id, rect: serveBox(side, id),
        // Behind the service line, where no serve that is in lands.
        at: spot(side, (id === "deuce" ? -1 : 1) * COURT.singlesHalfWidth * 0.75, COURT.serviceLineFromNet + 2.4) }];
    }),
  });
}

function placement(page: AnalysisPage, player: PlayerCard, side: SideId, part: string | null): ShotScene {
  const { marks, depth, inCount } = page.byPlayer[player.id].placement;
  const index = shotIndex(page);
  const third = COURT.halfLength / 3;
  const toneOf = ({ y, call }: (typeof marks)[number]) => (call === "in" ? depthZone(Math.abs(y)) : call);
  const shown = marks.filter((mark) => part === null || toneOf(mark) === part);
  return build(page, side, {
    id: `placement:${player.id}:${part ?? "all"}`,
    title: "打った球が落ちた場所", raised: true,
    found: shown.flatMap((mark) => {
      const at = index.get(mark.shotId);
      return at ? [{ at, tone: toneOf(mark) }] : [];
    }),
    counted: shown.length,
    tones: [
      ...DEPTH_ZONES.map((zone) => ({ id: zone, label: DEPTH_LABEL[zone], color: DEPTH_COLOR[zone] })),
      { id: "out", label: "アウト", color: OUTCOME_COLOR.miss }, { id: "unknown", label: "判定不明", color: OUTCOME_COLOR.unknown },
    ],
    zones: DEPTH_ZONES.flatMap((zone, i): FloorZone[] => {
      const value = text({ n: inCount, m: depth[zone] });
      return value === null ? [] : [{
        id: zone, title: DEPTH_LABEL[zone], value, color: DEPTH_COLOR[zone], strength: Math.min(1, depth[zone] / inCount), marked: part === zone,
        rect: onCourt(side, { minX: -COURT.doublesHalfWidth, maxX: COURT.doublesHalfWidth, minY: i * third, maxY: (i + 1) * third }),
        at: spot(side, -COURT.doublesHalfWidth + MARGIN_M, (i + 0.5) * third),
      }];
    }),
  });
}

function pressure(page: AnalysisPage, player: PlayerCard, side: SideId, part: string | null): ShotScene {
  const { ownErrors } = page.byPlayer[player.id].pressure;
  const chosen = IMPORTANCES.find((id) => id === part) ?? null;
  const shown: readonly Importance[] = chosen ? [chosen] : IMPORTANCES;
  return build(page, side, {
    id: `pressure:${player.id}:${part ?? "all"}`,
    title: chosen === null ? OWN_ERRORS_TITLE : chosen === "important" ? `${IMPORTANCE_LABEL.important}でのミス` : `${IMPORTANCE_LABEL.normal}のポイントでのミス`,
    found: shown.flatMap((id) => endings(page, ownErrors[id].pointIds, player.id).map((at) => ({ at, tone: id }))),
    counted: shown.reduce((sum, id) => sum + ownErrors[id].pointIds.length, 0),
    // Both are misses; the points beside the important ones are the grey ground they are read against.
    tones: [{ id: "important", label: IMPORTANCE_LABEL.important, color: OUTCOME_COLOR.miss }, { id: "normal", label: IMPORTANCE_LABEL.normal, color: OUTCOME_COLOR.unknown, quiet: chosen === null }],
  });
}

/** The two kinds of shots behind a key number: `counted` are those its percentage is about. */
interface KeyShots {
  counted: ToneSpec;
  others: ToneSpec;
  shots: (page: AnalysisPage, player: PlayerCard) => { at: Found; counted: boolean }[];
  /** Why a shot of the number may be missing here. */
  absent?: string;
}

const KEY_SHOTS: Record<KeyNumberId, KeyShots> = {
  first_serve_in: {
    counted: { id: "success", label: "入った", color: OUTCOME_COLOR.success }, others: { id: "miss", label: "フォルト", color: OUTCOME_COLOR.miss },
    shots: (page, player) => page.points.flatMap((point) => point.shots.flatMap((shot) => (
      shot.serve?.first?.playerId === player.id ? [{ at: { shot, point }, counted: shot.serve.first.in }] : []))),
  },
  serve_points_won: {
    counted: { id: "success", label: "得点した", color: OUTCOME_COLOR.success }, others: { id: "miss", label: "失点した", color: OUTCOME_COLOR.miss },
    // The serve that started the rally: the last one of the point.
    shots: (page, player) => page.points.flatMap((point) => {
      const shot = point.shots.findLast(({ serve }) => serve?.playerId === player.id && serve.won !== null);
      return shot ? [{ at: { shot, point }, counted: shot.serve!.won! }] : [];
    }),
  },
  return_miss: {
    counted: { id: "miss", label: "ミス", color: OUTCOME_COLOR.miss }, others: { id: "success", label: "返した", color: OUTCOME_COLOR.success },
    shots: (page, player) => page.points.flatMap((point) => point.shots.flatMap((shot) => {
      if (shot.role !== "return" || shot.hitterId !== player.id) return [];
      // A return that was played on was in, also when its own result is not known.
      const miss = shot === point.shots.at(-1) ? shot.miss : false;
      return miss === null ? [] : [{ at: { shot, point }, counted: miss }];
    })),
    absent: "返球がないか、位置がわかりません",
  },
  own_error_share: {
    counted: { id: "miss", label: "自分のミス", color: OUTCOME_COLOR.miss }, others: { id: "other", label: "ほかの失点", color: OUTCOME_COLOR.unknown, quiet: true },
    shots: (page, player) => {
      const { lostPointIds, kinds } = page.byPlayer[player.id].losses;
      const own = new Set(kinds.flatMap(({ pointIds }) => pointIds));
      return endings(page, lostPointIds ?? [], null).map((at) => ({ at, counted: own.has(at.point.id) }));
    },
  },
};

function keyNumber(page: AnalysisPage, player: PlayerCard, side: SideId, part: string | null): ShotScene | null {
  const values = page.byPlayer[player.id].keyNumbers;
  const spec = KEY_NUMBERS.find(({ id }) => id === part);
  if (!spec) return null;
  const { counted, others, shots, absent } = KEY_SHOTS[spec.id];
  return build(page, side, {
    id: `key-numbers:${player.id}:${spec.id}`, title: spec.label, tones: [counted, others], counted: values[spec.id]!.n, absent,
    found: shots(page, player).map((shot) => ({ at: shot.at, tone: (shot.counted ? counted : others).id })),
  });
}

/** Turns a shot over the court's long axis, so that every hitter of an arrangement stands on the same side. */
function flipped(shot: SceneShot): SceneShot {
  return {
    ...shot,
    flight: shot.flight && { ...shot.flight, runs: shot.flight.runs.map((run) => run.map(([t, x, y, z]) => [t, -x, y, z])) },
    contact: shot.contact && [-shot.contact[0], shot.contact[1], shot.contact[2]],
    landing: shot.landing && { ...shot.landing, x: -shot.landing.x },
  };
}

function formation(page: AnalysisPage, player: PlayerCard, side: SideId, part: string | null): ShotScene | null {
  const group = page.byPlayer[player.id].formation?.groups.find(({ key }) => formationKeyText(key) === part);
  if (!group) return null;
  const index = shotIndex(page);
  const labels = formationLabels(group.key);
  const scene = build(page, side, {
    id: `formation:${player.id}:${formationKeyText(group.key)}`,
    title: `味方 ${labels.own} × 相手 ${labels.opponent}`,
    found: group.shots.flatMap(({ shotId, miss }) => {
      const at = index.get(shotId);
      return at ? [{ at, tone: outcome(miss) }] : [];
    }),
    counted: group.shots.length, tones: OUTCOMES,
    // With the numbers of the courses behind the far baseline.
    box: courtPart(side, -COURT.halfLength - 2, COURT.halfLength + 2.2),
  });
  // Seen from behind the player, who hits from the right half: the reading the courses are counted by.
  const onRight = new Set(group.shots.filter(({ mirrored }) => mirrored === (side === "B")).map(({ shotId }) => shotId));
  // Every shot is laid over the one the players stand in.
  const stands = scene.stillShotId === null || onRight.has(scene.stillShotId);
  const turns = ({ shotId }: SceneShot) => onRight.has(shotId) !== stands;
  const lanes = LATERALS.flatMap((lateral): FloorZone[] => {
    if (group.landed === 0) return [];
    // Few landings stay counts; the note says of how many.
    const share = shareText({ n: group.landed, m: group.courses[lateral] }, "本")!;
    const value = share.kind === "percent" ? share.text : `${group.courses[lateral]}本`;
    const w = COURT.doublesHalfWidth;
    // The straight lane is on the side the hitter stands on.
    const [low, high] = lateral === "center" ? [-LANE_M, LANE_M] : (lateral === "straight") === stands ? [LANE_M, w] : [-w, -LANE_M];
    return [{
      id: lateral, title: COURSE_LABEL[lateral], value, color: OUTCOME_COLOR.success, strength: 0.9 * (group.courses[lateral] / Math.max(1, group.landed)), marked: false,
      rect: onCourt(side, { minX: low, maxX: high, minY: 0, maxY: COURT.halfLength }),
      at: spot(side, (low + high) / 2, COURT.halfLength + 1.5),
    }];
  });
  return {
    ...scene,
    shots: scene.shots.map((shot) => (turns(shot) ? flipped(shot) : shot)),
    zones: lanes,
    note: [
      group.landed > 0 ? `着地点がわかった${group.landed}本のコース。` : "着地点がわかった打球はありません。",
      scene.shots.some(turns) ? "左右をそろえて重ねています。" : null, scene.note,
    ].filter(Boolean).join(""),
  };
}

/** The scene of a section for a player; null when the section has nothing to draw. `wanted` is read as the section reads it (`chosenPart`). */
export function sectionScene(page: AnalysisPage, player: PlayerCard, section: ShotSectionId, wanted: string | null): ShotScene | null {
  const side = player.side;
  if (side === null) return null;
  const part = chosenPart(page, player, section, wanted);
  switch (section) {
    case "key-numbers": return keyNumber(page, player, side, part);
    case "losses": return losses(page, player, side, part);
    case "shots": return shots(page, player, side, part);
    case "formation": return formation(page, player, side, part);
    case "pressure": return pressure(page, player, side, part);
    case "serve": return serve(page, player, side, part);
    case "placement": return placement(page, player, side, part);
  }
}

const PAIRS: ToneSpec[] = [
  { id: "A", label: "ペアA", color: PAIR_COLOR.A }, { id: "B", label: "ペアB", color: PAIR_COLOR.B }, { id: "unknown", label: "打った人は不明", color: OUTCOME_COLOR.unknown },
];

/** Every ball of a point, in the colour of the pair that hit it. */
export function pointPaths(page: AnalysisPage, point: PointView): Pick<ShotScene, "shots" | "tones"> {
  const shots = point.shots.map((shot) => sceneShot(page, { shot, point }, shot.hitterSide ?? "unknown"));
  return { shots, tones: PAIRS.map((tone) => ({ ...tone, count: shots.filter((shot) => shot.tone === tone.id).length })) };
}

/**
 * A point worth opening with: one the player finished with a winner after the
 * longest rally, else the longest they played in. Without a player it is the
 * longest of the match.
 */
export function openingPoint(page: AnalysisPage, player: PlayerCard | null): { point: PointView; title: string } | null {
  const played = page.points.filter(({ shots, players }) => shots.length > 0 && (player === null || players.includes(player.id)));
  const longest = (points: readonly PointView[]) => points.reduce<PointView | null>((best, point) => (best === null || point.shots.length > best.shots.length ? point : best), null);
  const winner = player && longest(played.filter(({ finish }) => finish?.kind === "winner" && finish.by === player.id));
  if (player && winner) return { point: winner, title: `${player.name}が決めたポイント` };
  const point = longest(played);
  return point && { point, title: "いちばん長いラリー" };
}
