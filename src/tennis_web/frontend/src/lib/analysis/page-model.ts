/**
 * The match page's data: built once on the server from the checked API
 * responses, for all four players, so switching players only picks another
 * entry on the client. It carries no evidence, reasons or trajectories.
 */
import type { PositionAnalysis } from "@/lib/contract/position-analysis";
import type { ShotPoseAnalysis } from "@/lib/contract/shot-pose";
import type { ShotMetricTable } from "@/lib/contract/shot-analysis";
import type { Game, MatchDetail, MatchResult, Point, ServeAnalysis, ShotAnalysisRow, SideId, TerminalCause } from "@/lib/contract/types";
import { CAUSE_LABEL, ROLE_LABEL, shotResultLabel, STROKE_LABEL } from "@/lib/format";
import { formAnalysis, type FormAnalysis } from "./form";
import { formationAnalysis, type FormationAnalysis } from "./formation";
import { pointCall } from "./game-score";
import { playerInsights, type PlayerInsight } from "./insights";
import { keyNumbers, type KeyNumberId, type KeyNumberValue } from "./key-numbers";
import { placement, type Placement } from "./placement";
import { playerCards, type PlayerCard } from "./players";
import { OWN_ERROR_KINDS, ownErrors, pointFinish, type OwnErrorKind, type OwnErrors } from "./point-finish";
import { pressure, type Pressure } from "./pressure";
import { serveSummary, type ServeSummary } from "./serves";
import { shotGrid, type ShotGrid } from "./shot-grid";

export interface ShotView {
  id: string;
  index: number;
  hitterId: string | null;
  hitterSide: SideId | null;
  hitterName: string | null;
  /** e.g. "レシーブ・フォア". */
  label: string;
  speedKmh: number | null;
  result: { text: string; error: boolean };
  contact: { x: number; y: number } | null;
  landing: { x: number; y: number; call: "in" | "out" | "unknown"; estimated: boolean } | null;
  netFault: boolean;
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
  losses: { lost: number | null; kinds: LossKind[]; unattributed: OwnErrors["unattributed"]; estimated: boolean };
  /** Null when the match has no shot analysis. */
  grid: ShotGrid | null;
  serve: ServeSummary;
  placement: Placement;
  /** Null when the match generation has no positions. */
  formation: FormationAnalysis | null;
  /** Null when the match has no shot poses (`AnalysisPage.form.available`). */
  form: FormAnalysis | null;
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
    /** The statistics generation every response of the page was read from; the 3D comparison checks its poses against it. */
    generation: string;
  };
  players: PlayerCard[];
  /** The match has no best estimate, so every value is the strict reading. */
  strictOnly: boolean;
  flow: FlowGame[];
  /** Points that belong to none of `flow`: their game is unknown, or its counts disagree so it is not listed. */
  unplacedPointIds: string[];
  points: PointView[];
  /** The match generation has shot analysis (the grid). */
  shotAnalysis: boolean;
  /** The match has hitter poses at contact (フォームの違い). */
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

/** Every shot the form section links to (a dot, a representative) is a shot of a listed point. */
function checkFormLinks(form: FormAnalysis, points: readonly PointView[], playerId: string) {
  const shots = new Map(points.flatMap((point) => point.shots.map((shot) => [shot.id, point.id] as const)));
  const linked = form.rows.flatMap((row) => [
    ...[row.compare.success, row.compare.miss].filter((shot) => shot !== null),
    ...Object.values(row.features).flatMap((feature) => (feature ? [feature.success, feature.miss] : []))
      .flatMap((marks) => (marks.kind === "dots" ? marks.dots : [])),
  ]);
  for (const { shotId, pointId } of linked) {
    if (shots.get(shotId) !== pointId) {
      throw new Error(`The form of ${playerId} refers to shot ${shotId} of point ${pointId}, which the match does not list.`);
    }
  }
}

function shotView(shot: Point["shots"][number], names: ReadonlyMap<string, string>): ShotView {
  const hitterId = shot.hitter.playerId;
  return {
    id: shot.id,
    index: shot.index,
    hitterId,
    hitterSide: shot.hitter.side,
    hitterName: hitterId === null ? null : (names.get(hitterId) ?? null),
    label: [shot.role ? ROLE_LABEL[shot.role] : null, shot.stroke ? STROKE_LABEL[shot.stroke] : null].filter(Boolean).join("・") || "種類不明",
    speedKmh: shot.speedKmh === null ? null : Math.round(shot.speedKmh),
    result: shotResultLabel(shot),
    contact: shot.contact && { x: shot.contact.x, y: shot.contact.y },
    landing: shot.landing && { x: shot.landing.x, y: shot.landing.y, call: shot.landing.call, estimated: shot.landing.source === "estimated" },
    netFault: shot.netFault === true,
  };
}

function pointView(point: Point, games: ReadonlyMap<number, Game>, names: ReadonlyMap<string, string>): PointView {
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
    players: [...players],
    shots: point.shots.map((shot) => shotView(shot, names)),
  };
}

export function buildAnalysisPage({ match, shotRows, shotTable, serves, positions, shotPoses }: AnalysisInput): AnalysisPage {
  if (match.source.generation === null) throw new Error(`Match ${match.id} has no statistics generation.`);
  const formAvailable = shotPoses.unavailableReason === null;
  const players = playerCards(match.players, match.sides);
  const names = new Map(players.map((card) => [card.id, card.name]));
  const games = new Map(match.games.map((game) => [game.index, game]));
  const points = [...match.points].sort((a, b) => a.index - b.index).map((point) => pointView(point, games, names));
  const byPlayer = Object.fromEntries(players.map((card): [string, PlayerAnalysis] => {
    const errors = ownErrors(match.points, card.id, card.side);
    const analysis = {
      keyNumbers: keyNumbers(match, card.id, card.side),
      losses: {
        lost: errors.lostPoints?.length ?? null,
        kinds: OWN_ERROR_KINDS.flatMap((kind) => (errors.byKind[kind].length ? [{ kind, pointIds: errors.byKind[kind] }] : [])),
        unattributed: errors.unattributed,
        estimated: errors.estimated,
      },
      grid: shotTable === null ? null : shotGrid(shotTable, shotRows, card.id),
      serve: serveSummary(serves.serves, card.id),
      placement: placement(shotRows, card.id),
      formation: positions.unavailableReason === null ? formationAnalysis(shotRows, positions.positions, card.id) : null,
      form: formAvailable ? formAnalysis(shotPoses, card.id) : null,
      pressure: pressure(match.points, match.games, card.id, card.side),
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
