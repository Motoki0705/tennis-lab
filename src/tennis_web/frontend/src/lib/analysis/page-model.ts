/**
 * The match page's data: built once on the server from the checked API
 * responses, for all four players, so switching players only picks another
 * entry on the client. It carries no evidence and no reasons.
 */
import type { PositionAnalysis } from "@/lib/contract/position-analysis";
import type { ShotPoseAnalysis } from "@/lib/contract/shot-pose";
import { practicalShotPopulation, type ShotMetricTable } from "@/lib/contract/shot-analysis";
import type { Game, LandingCall, MatchDetail, MatchResult, Point, ServeAnalysis, ShotAnalysisRow, SideId, TerminalCause } from "@/lib/contract/types";
import { CAUSE_LABEL, type CountedResult, ROLE_LABEL, shotResultLabel, STROKE_LABEL } from "@/lib/format";
import { type Flight, flightOf } from "@/lib/stage/flight";
import { playerForm, type PlayerForm } from "./form";
import { formationAnalysis, type FormationAnalysis } from "./formation";
import { pointCall } from "./game-score";
import { playerInsights, type PlayerInsight } from "./insights";
import { keyNumbers, type KeyNumberId, type KeyNumberValue } from "./key-numbers";
import { landingCall, placement, type Placement } from "./placement";
import { playerCards, type PlayerCard } from "./players";
import { OWN_ERROR_KINDS, ownErrors, pointFinish, type OwnErrorKind, type OwnErrors } from "./point-finish";
import { pressure, type Pressure } from "./pressure";
import { serveSummary, type ServeSummary, serveView, type ServeView } from "./serves";
import { shotGrid, type ShotGrid } from "./shot-grid";

export interface ShotView {
  id: string;
  index: number;
  hitterId: string | null;
  hitterSide: SideId | null;
  hitterName: string | null;
  role: Point["shots"][number]["role"];
  /** Null for every other shot, and for a let. */
  serve: ServeView | null;
  /** The best reading of the result, as the sections count it; null when it is not known. */
  miss: boolean | null;
  /** The same in words. */
  result: string;
  /** e.g. "レシーブ・フォア". */
  label: string;
  speedKmh: number | null;
  /** When the ball was met, in seconds of the point's clip: the fitted contact, else the annotated frame. */
  timeSec: number;
  /** `z` is null where the height was not measured. */
  contact: { x: number; y: number; z: number | null } | null;
  /** With the call the sections count. */
  landing: { x: number; y: number; call: LandingCall } | null;
}

export interface PointView {
  id: string;
  index: number;
  gameIndex: number | null;
  /** e.g. "第3ゲーム · 2-1". */
  context: string;
  serverName: string | null;
  winnerSide: SideId | null;
  cause: TerminalCause;
  causeLabel: string;
  rallyLength: number | null;
  videoAvailable: boolean;
  /** Who ended the point, when known. */
  finish: { kind: "error" | "winner" | "other"; by: string | null } | null;
  /** Who won or ended it, or how a shot went, was estimated. */
  estimated: boolean;
  /** Players who served or hit a shot in the point. */
  players: string[];
  shots: ShotView[];
}

export interface FlowGame extends Pick<Game, "index" | "server" | "winner" | "gamesAfter" | "isFinalGame"> {
  pointIds: string[];
}

export interface LossKind {
  kind: OwnErrorKind;
  pointIds: string[];
}

export interface PlayerAnalysis {
  keyNumbers: Record<KeyNumberId, KeyNumberValue | null>;
  /** `unattributed`: points whose ending is unknown, which the loss breakdown and 重要ポイント leave out. */
  losses: { lostPointIds: string[] | null; kinds: LossKind[]; unattributed: OwnErrors["unattributed"]; estimated: boolean };
  /** Null when the match has no shot analysis. */
  grid: ShotGrid | null;
  serve: ServeSummary;
  placement: Placement;
  /** Null when the match generation has no positions. */
  formation: FormationAnalysis | null;
  /** Null when the match has no shot poses (`AnalysisPage.form.available`). */
  form: PlayerForm | null;
  pressure: Pressure;
  /** 「今日の3つ」 of the player. */
  insights: PlayerInsight[];
  /** Points the player served or hit in, in order. */
  pointIds: string[];
}

export interface AnalysisPage {
  match: {
    id: string;
    title: string;
    playedOn: string | null;
    venue: string | null;
    isDemo: boolean;
    result: MatchResult;
    sides: { id: SideId; label: string; labelIsPlaceholder: boolean }[];
    /** The statistics generation every response of the page was read from; the motions of the stage must be of the same one. */
    generation: string;
  };
  players: PlayerCard[];
  /** The match has no best estimate, so every value is the strict reading. */
  strictOnly: boolean;
  flow: FlowGame[];
  /** Points that belong to none of `flow`: their game is unknown, or its counts disagree so it is not listed. */
  unplacedPointIds: string[];
  points: PointView[];
  /** The measured ball paths by shot, for the stage. A shot without one has no entry. */
  flights: Record<string, Flight>;
  /** The match generation has shot analysis (the grid). */
  shotAnalysis: boolean;
  /** The match has hitter poses at contact (フォームの比較). */
  form: { available: boolean };
  byPlayer: Record<string, PlayerAnalysis>;
  coverage: { points: number; pointsWithWinner: number; shots: number; shotsConfirmed: number };
}

export interface AnalysisInput {
  match: MatchDetail;
  shotRows: readonly ShotAnalysisRow[];
  /** Null for a generation without shot analysis. */
  shotTable: ShotMetricTable | null;
  serves: ServeAnalysis;
  positions: PositionAnalysis;
  shotPoses: ShotPoseAnalysis;
}

/** Every measured shot of the form section is a shot of a listed point. */
function checkFormLinks({ groups }: PlayerForm, points: readonly PointView[], playerId: string) {
  const listed = new Map(points.flatMap((point) => point.shots.map((shot) => [shot.id, point.id] as const)));
  for (const { shotId, pointId } of groups.flatMap(({ shots }) => shots)) {
    if (listed.get(shotId) !== pointId) {
      throw new Error(`The form of ${playerId} refers to shot ${shotId} of point ${pointId}, which the match does not list.`);
    }
  }
}

/**
 * The match's points with the hitter and stroke of each shot as the statistics
 * count them. Where the best reading knows what the point list leaves open,
 * the list, the endings and the tables then speak of the same player.
 */
function countedPoints(points: readonly Point[], shotRows: readonly ShotAnalysisRow[], { serves }: ServeAnalysis): Point[] {
  const counted = new Map<string, NonNullable<ShotAnalysisRow["practicalPopulation"]>>();
  for (const row of shotRows) {
    const population = practicalShotPopulation(row);
    if (population) counted.set(row.id, population);
  }
  for (const { shotId, practicalPopulation: population } of serves) {
    if (shotId !== null && population) counted.set(shotId, { side: population.serverTeam, playerId: population.playerId, stroke: population.serveType });
  }
  return points.map((point) => ({
    ...point,
    shots: point.shots.map((shot) => {
      const known = counted.get(shot.id);
      if (!known) return shot;
      const { hitter } = shot;
      return {
        ...shot, stroke: known.stroke ?? shot.stroke,
        hitter: known.playerId === null || known.playerId === hitter.playerId ? hitter
          : { side: known.side ?? hitter.side, playerId: known.playerId, displayName: null, status: "estimated" as const },
      };
    }),
  }));
}

/** What the other responses add to the shots of the match detail, by shot. */
interface ShotFacts {
  /** Seconds from the annotated frame to the fitted contact. */
  offsetSec?: number;
  counted?: CountedResult | null;
  estimated?: boolean;
  serve?: ServeView | null;
}

function shotFacts(shotRows: readonly ShotAnalysisRow[], { serves }: ServeAnalysis, shotPoses: ShotPoseAnalysis): ReadonlyMap<string, ShotFacts> {
  const facts = new Map<string, ShotFacts>();
  const add = (shotId: string, fact: ShotFacts) => facts.set(shotId, { ...facts.get(shotId), ...fact });
  for (const { id, practicalOutcome } of shotRows) {
    add(id, { counted: practicalOutcome?.result ?? null, estimated: (practicalOutcome?.sources.length ?? 0) > 0 });
  }
  for (const { shotId, practicalPopulation } of serves) {
    if (shotId === null || !practicalPopulation) continue;
    const { result, resultSources } = practicalPopulation;
    add(shotId, { serve: serveView(practicalPopulation), counted: result, estimated: resultSources.length > 0 });
  }
  for (const { shotId, contactForm } of shotPoses.rows) if (contactForm) add(shotId, { offsetSec: contactForm.offsetSec });
  return facts;
}

/** A let and an unknown result are neither a miss nor a success. */
function isMiss(counted: CountedResult | null): boolean | null {
  return counted === null || counted === "let" ? null : counted !== "legal" && counted !== "in";
}

function shotView(shot: Point["shots"][number], names: ReadonlyMap<string, string>, facts: ReadonlyMap<string, ShotFacts>): ShotView {
  const hitterId = shot.hitter.playerId;
  const { offsetSec = 0, counted = null, serve = null } = facts.get(shot.id) ?? {};
  const call = shot.landing && landingCall(shot.role, shot.landing.practicalCall, counted);
  return {
    id: shot.id,
    index: shot.index,
    hitterId,
    hitterSide: shot.hitter.side,
    hitterName: hitterId === null ? null : (names.get(hitterId) ?? null),
    role: shot.role,
    serve,
    miss: isMiss(counted),
    result: shotResultLabel(counted, { netFault: shot.netFault, call }),
    label: [shot.role ? ROLE_LABEL[shot.role] : null, shot.stroke ? STROKE_LABEL[shot.stroke] : null].filter(Boolean).join("・") || "種類不明",
    speedKmh: shot.speedKmh === null ? null : Math.round(shot.speedKmh),
    timeSec: Math.round((shot.timeSec + offsetSec) * 1000) / 1000,
    contact: shot.contact && { x: shot.contact.x, y: shot.contact.y, z: shot.contact.heightM },
    landing: shot.landing && call && { x: shot.landing.x, y: shot.landing.y, call },
  };
}

function pointView(point: Point, games: ReadonlyMap<number, Game>, names: ReadonlyMap<string, string>, facts: ReadonlyMap<string, ShotFacts>): PointView {
  const game = point.gameIndex === null ? undefined : games.get(point.gameIndex);
  const gameLabel = point.gameIndex === null ? "ゲーム不明" : game?.isFinalGame ? "ファイナルゲーム" : `第${point.gameIndex + 1}ゲーム`;
  const score = point.scoreBefore ? pointCall(point.scoreBefore, point.server?.side ?? null, game?.isFinalGame ?? null) : null;
  const finish = pointFinish(point);
  const players = new Set<string>();
  if (point.server?.playerId) players.add(point.server.playerId);
  for (const shot of point.shots) if (shot.hitter.playerId) players.add(shot.hitter.playerId);
  const serverId = point.server?.playerId ?? null;
  return {
    id: point.id,
    index: point.index,
    gameIndex: point.gameIndex,
    context: score ? `${gameLabel} · ${score}` : gameLabel,
    serverName: serverId === null ? null : (names.get(serverId) ?? null),
    winnerSide: point.winner?.side ?? null,
    cause: point.terminalCause,
    causeLabel: CAUSE_LABEL[point.terminalCause],
    rallyLength: point.rallyLength,
    videoAvailable: point.media.videoAvailable,
    finish: finish && { kind: finish.kind, by: finish.by },
    estimated: finish?.estimated === true || point.shots.some(({ id }) => facts.get(id)?.estimated),
    players: [...players],
    shots: point.shots.map((shot) => shotView(shot, names, facts)),
  };
}

function flights(shotRows: readonly ShotAnalysisRow[], { serves }: ServeAnalysis): Record<string, Flight> {
  const paths = [...serves.map(({ shotId, trajectory }) => ({ shotId, trajectory })), ...shotRows.map(({ id, trajectory }) => ({ shotId: id, trajectory }))];
  return Object.fromEntries(paths.flatMap(({ shotId, trajectory }) => (shotId !== null && trajectory !== null ? [[shotId, flightOf(trajectory)]] : [])));
}

export function buildAnalysisPage({ match, shotRows, shotTable, serves, positions, shotPoses }: AnalysisInput): AnalysisPage {
  if (match.source.generation === null) throw new Error(`Match ${match.id} has no statistics generation.`);
  const formAvailable = shotPoses.unavailableReason === null;
  const players = playerCards(match.players, match.sides);
  const names = new Map(players.map((card) => [card.id, card.name]));
  const games = new Map(match.games.map((game) => [game.index, game]));
  const facts = shotFacts(shotRows, serves, shotPoses);
  const counted = countedPoints(match.points, shotRows, serves);
  const points = [...counted].sort((a, b) => a.index - b.index).map((point) => pointView(point, games, names, facts));
  const byPlayer = Object.fromEntries(players.map((card): [string, PlayerAnalysis] => {
    const errors = ownErrors(counted, card.id, card.side);
    const analysis = {
      keyNumbers: keyNumbers({ metrics: match.metrics, points: counted }, card.id, card.side),
      losses: {
        lostPointIds: errors.lostPoints,
        kinds: OWN_ERROR_KINDS.flatMap((kind) => (errors.byKind[kind].length ? [{ kind, pointIds: errors.byKind[kind] }] : [])),
        unattributed: errors.unattributed,
        estimated: errors.estimated,
      },
      grid: shotTable === null ? null : shotGrid(shotTable, shotRows, card.id),
      serve: serveSummary(serves.serves, card.id),
      placement: placement(shotRows, card.id),
      formation: positions.unavailableReason === null ? formationAnalysis(shotRows, positions.positions, card.id) : null,
      form: formAvailable ? playerForm(shotPoses.rows, card.id, (shotId) => isMiss(facts.get(shotId)?.counted ?? null)) : null,
      pressure: pressure(counted, match.games, card.id, card.side),
      pointIds: points.filter((point) => point.players.includes(card.id)).map(({ id }) => id),
    };
    if (analysis.form) checkFormLinks(analysis.form, points, card.id);
    return [card.id, { ...analysis, insights: playerInsights(analysis) }];
  }));
  return {
    match: {
      id: match.id,
      title: match.title,
      playedOn: match.playedOn,
      venue: match.venue,
      isDemo: match.isDemo,
      result: match.result,
      sides: match.sides.map(({ id, label, labelIsPlaceholder }) => ({ id, label, labelIsPlaceholder })),
      generation: match.source.generation,
    },
    players,
    strictOnly: !match.bestEstimateAvailable,
    flow: match.games.map(({ index, server, winner, gamesAfter, isFinalGame }) => ({
      index, server, winner, gamesAfter, isFinalGame,
      pointIds: points.filter((point) => point.gameIndex === index).map(({ id }) => id),
    })),
    unplacedPointIds: points.filter((point) => point.gameIndex === null || !games.has(point.gameIndex)).map(({ id }) => id),
    points,
    flights: flights(shotRows, serves),
    shotAnalysis: shotTable !== null,
    form: { available: formAvailable },
    byPlayer,
    coverage: {
      points: match.coverage.pointsTotal,
      pointsWithWinner: match.coverage.pointsWithWinner,
      shots: shotRows.length,
      shotsConfirmed: shotRows.filter((row) => row.outcome.kind === "confirmed").length,
    },
  };
}
