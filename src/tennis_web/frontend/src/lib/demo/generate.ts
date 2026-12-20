/**
 * Synthetic soft tennis doubles matches for the prototype.
 *
 * Everything here is invented: no name, score or position comes from a real
 * match. The generator plays the role of the backend, so it also produces the
 * metric cells and insights in the shape the API will return. When the API
 * exists, this module is only used by the explicit `demo` data source.
 */
import { metricPresentation } from "@/lib/contract/statistics-copy";
import { depthZone } from "@/lib/court/geometry";
import type {
  EstimatedInputGroup,
  EstimationMode,
  EstimationSource,
  Game,
  Insight,
  MatchDetail,
  MatchSide,
  MetricCell,
  MetricDefinition,
  MetricEvidence,
  MetricValue,
  ServeAnalysisRow,
  Point,
  PointEndings,
  PointScore,
  PositionPage,
  PracticalMetricEvidence,
  PracticalSource,
  ServeAnalysis,
  Shot,
  ShotPage,
  ShotRole,
  SideId,
  StrokeType,
  TerminalCause,
} from "@/lib/contract/types";
import { cellOf, excludedSample, unknownSample, type Sample } from "./analytics-rules";
import { buildDemoPositionAnalysis, DEMO_POSITION_DEFINITION } from "./positions";
import { createRng, type Rng } from "./random";
import { buildDemoServeAnalysis, SERVE_METRIC_DEFINITIONS } from "./serve-analysis";
import { buildDemoShotAnalysis } from "./shot-analysis";

const GAMES_TO_WIN = 5;
const GAMES_TO_PLAY = 9;

const METRIC_DEFINITIONS: Omit<MetricDefinition, "definitionVersion" | "scope" | "label" | "description">[] = [
  { id: "game.service_win_rate", group: "scoring", unit: "ratio", higherIsBetter: true },
  { id: "score.break_point_saved_rate", group: "scoring", unit: "ratio", higherIsBetter: true },
  { id: "points_won_rate", group: "scoring", unit: "ratio", higherIsBetter: true },
  { id: "service_points_won_rate", group: "serve", unit: "ratio", higherIsBetter: true },
  { id: "first_serve_in_rate", group: "serve", unit: "ratio", higherIsBetter: true },
  { id: "double_faults", group: "serve", unit: "count", higherIsBetter: false },
  { id: "avg_serve_speed", group: "serve", unit: "kmh", higherIsBetter: true },
  { id: "return_error_rate", group: "return", unit: "ratio", higherIsBetter: false },
  { id: "return.in_play_rate", group: "return", unit: "ratio", higherIsBetter: true },
  { id: "avg_rally_length", group: "rally", unit: "shots", higherIsBetter: null },
  { id: "net_errors", group: "rally", unit: "count", higherIsBetter: false },
  { id: "avg_net_clearance", group: "rally", unit: "m", higherIsBetter: null },
  { id: "volley_winner_rate", group: "rally", unit: "ratio", higherIsBetter: true },
];

interface DemoSpec {
  bestEstimateAvailable: boolean;
  id: string;
  seed: number;
  title: string;
  playedOn: string;
  venue: string;
  sides: [MatchSide, MatchSide];
  /** Probability that side A wins a rally exchange, per shot. */
  edgeA: number;
  /** A player whose rally shots of one stroke end in an error this many times as often (a weakness to find in the form section). */
  weakStroke?: { playerId: string; stroke: StrokeType; errorFactor: number };
}

const PAIR_METRICS = new Set(["points_won_rate", "avg_rally_length", "volley_winner_rate"]);

const DEMO_SPECS: DemoSpec[] = [
  {
    id: "demo-001",
    bestEstimateAvailable: true,
    seed: 20261128,
    title: "秋季リーグ 第3戦",
    playedOn: "2026-11-28",
    venue: "デモ会場 第1コート",
    sides: [
      side("A", "デモペアA", ["前衛 A1", "後衛 A2"]),
      side("B", "デモペアB", ["前衛 B1", "後衛 B2"]),
    ],
    edgeA: 0.54,
  },
  {
    id: "demo-002",
    bestEstimateAvailable: false,
    seed: 20261115,
    title: "練習試合",
    playedOn: "2026-11-15",
    venue: "デモ会場 第2コート",
    sides: [
      side("A", "デモペアA", ["前衛 A1", "後衛 A2"]),
      side("B", "デモペアC", ["前衛 C1", "後衛 C2"]),
    ],
    edgeA: 0.47,
  },
  {
    id: "demo-003",
    bestEstimateAvailable: false,
    seed: 20261101,
    title: "新人戦 2回戦",
    playedOn: "2026-11-01",
    venue: "デモ会場 第4コート",
    sides: [
      side("A", "デモペアA", ["前衛 A1", "後衛 A2"]),
      side("B", "デモペアD", ["前衛 D1", "後衛 D2"]),
    ],
    edgeA: 0.58,
    weakStroke: { playerId: "A2", stroke: "forehand", errorFactor: 3.5 },
  },
];

function side(id: SideId, label: string, names: [string, string]): MatchSide {
  const prefix = label.slice(-1);
  return {
    id,
    label,
    labelIsPlaceholder: false,
    players: [
      { id: `${prefix}1`, displayName: names[0], nameIsPlaceholder: false, role: "front" },
      { id: `${prefix}2`, displayName: names[1], nameIsPlaceholder: false, role: "back" },
    ],
  };
}

const other = (s: SideId): SideId => (s === "A" ? "B" : "A");
/** Direction of play in the normalised frame: A hits towards +y. */
const towards = (s: SideId) => (s === "A" ? 1 : -1);

interface PointPlan {
  shots: Shot[];
  winnerSide: SideId;
  cause: TerminalCause;
}

function playPoint(
  rng: Rng,
  spec: DemoSpec,
  pointId: string,
  clipId: string,
  server: { side: SideId; playerId: string },
  receiverPlayerId: string,
  deuceCourt: boolean,
): PointPlan {
  const shots: Shot[] = [];
  let t = 0;
  const serverSide = server.side;
  const receiverSide = other(serverSide);
  const sides = Object.fromEntries(spec.sides.map((s) => [s.id, s])) as Record<SideId, MatchSide>;

  const addShot = (input: Omit<Shot, "id" | "index" | "timeSec" | "clipId" | "courtEndSource" | "contactMissingReason" | "landingMissingReason">) => {
    const shot: Shot = {
      id: `${pointId}-s${shots.length + 1}`,
      index: shots.length + 1,
      timeSec: Number(t.toFixed(2)),
      clipId,
      courtEndSource: null,
      contactMissingReason: input.contact === null ? "demo_contact_missing" : null,
      landingMissingReason: input.landing === null ? "demo_landing_missing" : null,
      ...input,
    };
    shots.push(shot);
    t += rng.range(0.9, 1.6);
    return shot;
  };

  const hitterRef = (sideId: SideId, playerId: string) => {
    const r = rng.next();
    if (r < 0.1) return { side: sideId, playerId: null, displayName: null, status: "unknown" as const };
    const displayName = sides[sideId].players.find((player) => player.id === playerId)?.displayName ?? playerId;
    return { side: sideId, playerId, displayName, status: r < 0.8 ? ("confirmed" as const) : ("estimated" as const) };
  };

  const maybeSpeed = (lo: number, hi: number) => (rng.chance(0.78) ? Math.round(rng.range(lo, hi)) : null);
  const maybeClearance = () => (rng.chance(0.72) ? Number(rng.range(0.15, 1.9).toFixed(2)) : null);

  const landingObserved = (x: number, y: number, call: "in" | "out") => {
    const r = rng.next();
    if (r < 0.1) return null;
    const estimated = r >= 0.9;
    const sources: PracticalSource[] = [estimated ? "estimated_landing" : "observed_landing"];
    if (estimated && r >= 0.95) sources.push("nominal_line_call");
    return {
      x: Number(x.toFixed(2)),
      y: Number(y.toFixed(2)),
      source: estimated ? ("estimated" as const) : ("observed" as const),
      call: estimated && r >= 0.95 ? ("unknown" as const) : call,
      practicalCall: call,
      practicalSources: sources,
    };
  };

  // --- Serve ---------------------------------------------------------------
  const overhead = rng.chance(0.8);
  const serveStroke: StrokeType = overhead ? "serve_overhead" : "serve_underhand";
  const dir = towards(serverSide);
  // Server stands on its right (deuce) or left (ad) half; the serve goes cross-court.
  const serverX = (deuceCourt ? 1 : -1) * dir * rng.range(0.8, 3.2);
  const serveContact = {
    x: Number(serverX.toFixed(2)),
    y: Number((-dir * rng.range(11.9, 12.6)).toFixed(2)),
    heightM: Number((overhead ? rng.range(2.3, 2.7) : rng.range(0.4, 0.9)).toFixed(2)),
  };
  const serveTarget = () => ({
    x: -Math.sign(serverX) * rng.range(0.3, 4.0),
    y: dir * rng.range(2.0, 6.2),
  });

  const firstIn = rng.chance(serverSide === "A" ? 0.68 : 0.62);
  for (let attempt = 1; attempt <= 2; attempt += 1) {
    const inServe = attempt === 1 ? firstIn : rng.chance(0.9);
    const target = serveTarget();
    if (inServe) {
      addShot({
        hitter: hitterRef(serverSide, server.playerId),
        stroke: serveStroke,
        role: "serve",
        contact: serveContact,
        landing: landingObserved(target.x, target.y, "in"),
        netFault: false,
        speedKmh: maybeSpeed(attempt === 1 ? 105 : 80, attempt === 1 ? 155 : 115),
        netClearanceM: maybeClearance(),
      });
      break;
    }
    const intoNet = rng.chance(0.55);
    addShot({
      hitter: hitterRef(serverSide, server.playerId),
      stroke: serveStroke,
      role: "serve",
      contact: serveContact,
      landing: intoNet ? null : landingObserved(target.x, dir * rng.range(6.5, 8.0), "out"),
      netFault: intoNet,
      speedKmh: maybeSpeed(95, 150),
      netClearanceM: null,
    });
    if (attempt === 2) {
      return { shots, winnerSide: receiverSide, cause: "double_fault" };
    }
  }

  // --- Rally ---------------------------------------------------------------
  let hitterSide = receiverSide;
  let role: ShotRole = "return";
  for (let n = 0; n < 40; n += 1) {
    const edge = hitterSide === "A" ? spec.edgeA : 1 - spec.edgeA;
    const team = sides[hitterSide];
    const front = team.players[0];
    const back = team.players[1];
    const atNet = role !== "return" && rng.chance(0.3);
    const player = role === "return" ? receiverPlayerId : atNet ? front.id : back.id;
    const stroke: StrokeType = atNet
      ? rng.weighted([
          ["volley_forehand", 0.45],
          ["volley_backhand", 0.35],
          ["smash", 0.2],
        ] as const)
      : rng.weighted([
          ["forehand", 0.72],
          ["backhand", 0.28],
        ] as const);
    const d = towards(hitterSide);
    // Volleys spread up to the service line; ground strokes from the service line to behind the baseline.
    const contactY = atNet ? -d * rng.range(1.5, 6.2) : -d * rng.range(6.2, 14.0);
    const contact = {
      x: Number(rng.range(-4.8, 4.8).toFixed(2)),
      y: Number(contactY.toFixed(2)),
      heightM: rng.chance(0.85)
        ? Number(
            (stroke === "smash" ? rng.range(2.3, 2.9) : atNet ? rng.range(0.9, 1.9) : rng.range(0.4, 1.3)).toFixed(2),
          )
        : null,
    };

    const weak = spec.weakStroke?.playerId === player && spec.weakStroke.stroke === stroke && role === "rally";
    const errorP = (role === "return" ? 0.16 : 0.13) * (1.25 - edge) * (weak ? spec.weakStroke!.errorFactor : 1);
    const winnerP = (atNet ? 0.32 : 0.07) * (0.6 + edge);
    const r = rng.next();
    const speed = maybeSpeed(atNet ? 55 : 70, stroke === "smash" ? 130 : 115);

    if (r < errorP) {
      const kind = rng.weighted([
        ["net_error", 0.5],
        ["out_long", 0.35],
        ["out_wide", 0.15],
      ] as const);
      const landing =
        kind === "net_error"
          ? null
          : kind === "out_long"
            ? landingObserved(rng.range(-4.5, 4.5), d * rng.range(12.0, 13.6), "out")
            : landingObserved(rng.pick([-1, 1]) * rng.range(5.6, 6.6), d * rng.range(4, 11), "out");
      addShot({
        hitter: hitterRef(hitterSide, player),
        stroke,
        role,
        contact,
        landing,
        netFault: kind === "net_error",
        speedKmh: speed,
        netClearanceM: kind === "net_error" ? null : maybeClearance(),
      });
      return { shots, winnerSide: other(hitterSide), cause: kind };
    }

    const deepBias = hitterSide === "A" ? 0.55 : 0.45;
    const yAbs = atNet
      ? rng.range(2.0, 8.5)
      : rng.chance(deepBias)
        ? rng.range(7.9, 11.6)
        : rng.range(2.5, 7.9);
    addShot({
      hitter: hitterRef(hitterSide, player),
      stroke,
      role,
      contact,
      landing: landingObserved(rng.range(-5.2, 5.2), d * yAbs, "in"),
      netFault: false,
      speedKmh: speed,
      netClearanceM: maybeClearance(),
    });
    if (r < errorP + winnerP) {
      return { shots, winnerSide: hitterSide, cause: atNet ? "winner" : "unreturned" };
    }
    hitterSide = other(hitterSide);
    role = "rally";
  }
  return { shots, winnerSide: hitterSide, cause: "unknown" };
}

function gameWinner(points: Record<SideId, number>, finalGame: boolean): SideId | null {
  const target = finalGame ? 7 : 4;
  for (const s of ["A", "B"] as const) {
    if (points[s] >= target && points[s] - points[other(s)] >= 2) return s;
  }
  return null;
}

interface DemoGeneration {
  match: MatchDetail;
  shots: ShotPage;
  positions: Omit<PositionPage, "offset" | "limit">;
  serves: ServeAnalysis;
}

function buildMatch(spec: DemoSpec, requested: EstimationMode): DemoGeneration {
  const estimationMode = spec.bestEstimateAvailable ? requested : "strict";
  const source: EstimationSource = {
    estimationMode,
    fallbackReason: requested === estimationMode ? null : "best_estimate_unavailable",
  };
  const filledWinners = new Set<string>();
  const rng = createRng(spec.seed);
  const points: Point[] = [];
  const gameRows: Game[] = [];
  const games: Record<SideId, number> = { A: 0, B: 0 };
  let serveSide: SideId = rng.chance(0.5) ? "A" : "B";
  const sides = Object.fromEntries(spec.sides.map((s) => [s.id, s])) as Record<SideId, MatchSide>;

  for (let gameIndex = 0; gameIndex < GAMES_TO_PLAY; gameIndex += 1) {
    if (games.A === GAMES_TO_WIN || games.B === GAMES_TO_WIN) break;
    const finalGame = games.A === GAMES_TO_WIN - 1 && games.B === GAMES_TO_WIN - 1;
    const pts: Record<SideId, number> = { A: 0, B: 0 };
    let n = 0;
    while (gameWinner(pts, finalGame) === null) {
      // In the final game the serve changes every two points.
      const gameServer: SideId = finalGame ? (Math.floor((n + 1) / 2) % 2 === 0 ? serveSide : other(serveSide)) : serveSide;
      // Partners alternate every two points.
      const serverPlayer = sides[gameServer].players[Math.floor(n / 2) % 2];
      const receiverPlayer = sides[other(gameServer)].players[n % 2];
      const pointId = `${spec.id}-p${points.length + 1}`;
      const clipId = `${spec.id}/clip_${String(points.length).padStart(3, "0")}`;
      const scoreBefore: PointScore = { games: { ...games }, points: { ...pts } };
      const plan = playPoint(
        rng,
        spec,
        pointId,
        clipId,
        { side: gameServer, playerId: serverPlayer.id },
        receiverPlayer.id,
        n % 2 === 0,
      );
      const r = rng.next();
      // Some inferred winners are available in both readings. A separate
      // group models missing winner inputs filled only in the best estimate.
      const needsEstimate = spec.bestEstimateAvailable && r >= 0.72 && r < 0.82;
      const missing = r >= 0.82 || (needsEstimate && estimationMode === "strict");
      if (needsEstimate && !missing) filledWinners.add(pointId);
      const winnerStatus = missing ? null : r < 0.62 ? "confirmed" : "estimated";
      points.push({
        id: pointId,
        index: points.length + 1,
        gameIndex,
        scoreBefore,
        scoreAfter: null,
        server: { side: gameServer, playerId: serverPlayer.id, displayName: serverPlayer.displayName, playerHoldReason: null },
        winner: winnerStatus ? { side: plan.winnerSide, status: winnerStatus, source: winnerStatus === "estimated" ? "inferred" : "demo" } : null,
        winnerHoldReason: null,
        terminalCause: winnerStatus ? plan.cause : "unknown",
        terminalCauseEvidence: null,
        terminalCauseHoldReason: null,
        rallyLength: plan.shots.length,
        durationSec: Number((plan.shots.at(-1)?.timeSec ?? 0).toFixed(1)) + 1.5,
        media: { videoAvailable: false, clipId },
        shots: plan.shots,
      });
      pts[plan.winnerSide] += 1;
      n += 1;
    }
    const w = gameWinner(pts, finalGame);
    if (w === null) throw new Error("game ended without a winner");
    games[w] += 1;
    gameRows.push({ index: gameIndex, server: serveSide, winner: w, gamesAfter: { ...games }, isFinalGame: finalGame });
    serveSide = other(serveSide);
  }

  const winner: SideId = games.A > games.B ? "A" : "B";
  const allShots = points.flatMap((p) => p.shots);
  const generation = `${spec.id}-demo-${estimationMode}`;
  const playerIds = spec.sides.flatMap(({ players }) => players.map(({ id }) => id));
  const shotAnalysis = buildDemoShotAnalysis(spec.seed, generation, points, playerIds, source);
  const positionAnalysis = buildDemoPositionAnalysis(spec.seed, generation, points, spec.sides, source);
  const serveAnalysis = buildDemoServeAnalysis(spec.id, generation, points, playerIds, source);
  const detail: MatchDetail = {
    bestEstimateAvailable: spec.bestEstimateAvailable,
    id: spec.id,
    title: spec.title,
    playedOn: spec.playedOn,
    importedAt: `${spec.playedOn}T21:00:00+09:00`,
    venue: spec.venue,
    sport: "soft_tennis",
    format: { kind: "doubles", gamesToPlay: GAMES_TO_PLAY },
    sides: spec.sides,
    players: spec.sides.flatMap((side) => side.players),
    pairs: spec.sides.map((side) => ({
      id: `${spec.id}-${side.id}`,
      label: side.label,
      labelIsPlaceholder: side.labelIsPlaceholder,
      side: side.id,
      playerIds: side.players.map((player) => player.id),
    })),
    result: { games: { ...games }, winner, status: "confirmed" },
    coverage: {
      pointsTotal: points.length,
      pointsWithWinner: points.filter((p) => p.winner).length,
      pointsWithConfirmedWinner: points.filter((p) => p.winner?.status === "confirmed").length,
      unresolvedPointCandidates: 0,
      shotsTotal: allShots.length,
      shotsWithLanding: allShots.filter((s) => s.landing).length,
    },
    source: {
      inputPolicy: "auto",
      ...source,
      release: "demo-synthetic",
      manifestSha256: null,
      generation,
      definitionVersion: "demo.v0",
      generatedAt: `${spec.playedOn}T20:00:00+09:00`,
    },
    metricsStatus: "current",
    isDemo: true,
    metricDefinitions: [
      ...METRIC_DEFINITIONS.flatMap((definition): MetricDefinition[] => {
        const side: MetricDefinition = { ...definition, ...metricPresentation(definition.id), scope: "side", definitionVersion: "demo.v0" };
        return PAIR_METRICS.has(definition.id) ? [side] : [side, { ...side, scope: "player" }];
      }),
      ...shotAnalysis.definitions,
      ...SERVE_METRIC_DEFINITIONS,
      DEMO_POSITION_DEFINITION,
      { ...DEMO_POSITION_DEFINITION, scope: "player" },
    ],
    metrics: [],
    insights: [],
    games: gameRows,
    pointEndings: { causes: [], excludedPoints: 0 },
    points,
  };
  detail.metrics = [...computeMetrics(detail, filledWinners, serveAnalysis.serves), ...shotAnalysis.cells, ...serveAnalysis.metrics, ...positionAnalysis.cells];
  detail.pointEndings = computePointEndings(detail.points, filledWinners);
  detail.insights = buildInsights(detail);
  return { match: detail, shots: shotAnalysis.page, positions: positionAnalysis.data, serves: serveAnalysis };
}

// --- Metrics (the backend's job; the frontend only displays them) -----------

const ratio = (num: number, den: number) => (den > 0 ? num / den : 0);

function winnerInputs(count: number): EstimatedInputGroup[] {
  return [{ rule: "minimum_rejection_path", reason: "winner_unknown", table: "match_sequence_transitions", count }];
}

/**
 * Only confirmed outcomes constrain a statistic. Estimated winners and the
 * causes attached to them count as unresolved, like unknown ones.
 */
export function isResolved(p: Point): p is Point & { winner: { side: SideId; status: "confirmed" } } {
  return p.winner?.status === "confirmed";
}

/**
 * A player's serve rates from that player's `/serves` rows, as the backend
 * counts them: first serves with a known result (lets left out), and the
 * points served with a known outcome. The serve section reads the same rows.
 */
function playerServeRates(rows: readonly ServeAnalysisRow[], playerId: string): { firstIn: MetricValue; pointsWon: MetricValue } {
  const own = rows.filter((row) => row.practicalPopulation?.playerId === playerId && row.practicalPopulation.result !== "let");
  const firsts = own.filter((row) => row.serveNumber === 1);
  const known = firsts.filter((row) => row.practicalPopulation!.result !== null);
  const firstIn = known.filter((row) => row.practicalPopulation!.result === "in").length;
  const served = new Map<string, "won" | "lost" | null>();
  for (const row of own) if (row.pointId !== null) served.set(row.pointId, row.practicalPopulation!.pointOutcome);
  const outcomes = [...served.values()].filter((outcome) => outcome !== null);
  const won = outcomes.filter((outcome) => outcome === "won").length;
  const rate = (numerator: number, denominator: number, unresolved: number, reason: string): MetricValue =>
    denominator === 0 ? { kind: "unavailable", reason }
      : { kind: "reference", value: numerator / denominator, numerator, denominator, unresolved };
  return {
    firstIn: rate(firstIn, known.length, firsts.length - known.length, "serve_result_unresolved"),
    pointsWon: rate(won, outcomes.length, served.size - outcomes.length, "winner_unknown"),
  };
}

function computeMetrics(match: MatchDetail, filledWinners: ReadonlySet<string>, serveRows: readonly ServeAnalysisRow[]): MetricCell[] {
  const cells: MetricCell[] = [];
  for (const { side: s, playerId } of match.sides.flatMap(({ id, players }) => [
    { side: id, playerId: null }, ...players.map((player) => ({ side: id, playerId: player.id })),
  ])) {
    const push = (metricId: string, value: MetricValue, evidence: MetricEvidence | null = null) => {
      if (playerId !== null && PAIR_METRICS.has(metricId)) return;
      cells.push({ metricId, side: playerId === null ? s : null, playerId, condition: null, value, evidence });
    };
    const ownShot = (shot: Shot) => shot.hitter.side === s && (playerId === null || shot.hitter.playerId === playerId);

    const pushPointRate = (metricId: string, points: Point[]) => {
      const confirmed = points.filter(isResolved);
      const counted = points.filter((p) => p.winner !== null);
      const wins = (items: Point[]) => items.filter((p) => p.winner?.side === s).length;
      const strictWins = wins(confirmed);
      const unconfirmed = points.length - confirmed.length;
      const estimatedCount = counted.length - confirmed.length;
      const unknownCount = points.length - counted.length;
      const filled = points.filter((p) => filledWinners.has(p.id)).length;
      const numerator = wins(counted);
      const denominator = counted.length;
      const value: MetricValue = denominator === 0
        ? { kind: "unavailable", reason: "winner_unknown" }
        : unconfirmed === 0
          ? { kind: "confirmed", value: numerator / denominator, numerator, denominator }
          : { kind: "reference", value: numerator / denominator, numerator, denominator, unresolved: unknownCount };
      push(metricId, value, {
        snapshotId: `${match.source.generation}:${metricId}:${playerId === null ? s : `player:${playerId}`}`,
        subjectType: playerId === null ? "team" : "player",
        subjectId: playerId ?? s,
        filters: {},
        binVersion: null,
        status: confirmed.length ? "complete" : "unavailable",
        estimateKind: unconfirmed ? "bounds" : denominator ? "exact" : "unavailable",
        numerator: strictWins,
        denominator: confirmed.length,
        candidateCount: points.length,
        unknownCount: 0,
        unknownByReason: {},
        excludedByReason: unconfirmed ? { outcome_dependent_confirmation: unconfirmed } : {},
        estimatedInputCount: filled,
        ...(filled > 0 && { estimatedInputBreakdown: winnerInputs(filled) }),
        winnerSource: null,
        strictValue: unconfirmed === 0 ? value : {
          kind: "interval", low: strictWins / points.length, high: (strictWins + unconfirmed) / points.length,
          reference: null, denominator: confirmed.length, unresolved: unconfirmed,
        },
        practical: {
          version: "ledger_practical.v2",
          value: value.kind !== "unavailable" ? value.value : null,
          numerator, denominator, candidateCount: points.length, unknownCount, estimatedCount,
          bySource: estimatedCount > 0 ? { inferred_winner: estimatedCount } : {},
          measurementSum: null,
        },
      });
    };
    pushPointRate("points_won_rate", match.points);
    const servePoints = match.points.filter((p) => p.server?.side === s && (playerId === null || p.server.playerId === playerId));
    const serveRates = playerId === null ? null : playerServeRates(serveRows, playerId);
    if (serveRates === null) pushPointRate("service_points_won_rate", servePoints);
    else push("service_points_won_rate", serveRates.pointsWon);
    pushPointRate("score.break_point_saved_rate", servePoints.filter((point) => {
      const game = match.games.find(({ index }) => index === point.gameIndex);
      if (!point.scoreBefore || game?.isFinalGame !== false) return false;
      const receiver = other(s);
      const points = { ...point.scoreBefore.points };
      points[receiver] += 1;
      return gameWinner(points, false) === receiver;
    }));
    const gameSamples = match.games.map((game): Sample => {
      if (game.isFinalGame) return excludedSample("final_game_or_tiebreak");
      if (game.server !== s) return excludedSample("other_game_role");
      if (playerId !== null) {
        const servers = new Set(match.points.filter((point) => point.gameIndex === game.index).map((point) => point.server?.playerId));
        const [server] = servers;
        if (servers.size !== 1 || server == null) return unknownSample("game_server_player_unresolved");
        if (server !== playerId) return excludedSample("other_player");
      }
      return { kind: "counted", hit: game.winner === s, measurement: null, reference: false };
    });
    const serviceGames = cellOf(gameSamples, true, {
      snapshotId: `demo:game.service_win_rate:${playerId ?? s}`,
      subjectType: playerId === null ? "team" : "player", subjectId: playerId ?? s,
      filters: {}, binVersion: null, candidateCount: gameSamples.length, winnerSource: null,
    }, gameSamples);
    push("game.service_win_rate", serviceGames.value, serviceGames.evidence);
    // A first serve is in when the point continues without a second serve.
    const firstServes = servePoints.filter((p) => p.shots[0]?.role === "serve");
    const firstIn = firstServes.filter((p) => p.shots[1]?.role !== "serve").length;
    push("first_serve_in_rate", serveRates !== null ? serveRates.firstIn : {
      kind: "confirmed",
      value: ratio(firstIn, firstServes.length),
      numerator: firstIn,
      denominator: firstServes.length,
    });
    const dfs = servePoints.filter((p) => isResolved(p) && p.terminalCause === "double_fault").length;
    const dfUnknown = servePoints.filter((p) => !isResolved(p)).length;
    push(
      "double_faults",
      dfUnknown === 0
        ? { kind: "confirmed", value: dfs, numerator: null, denominator: null }
        : { kind: "reference", value: dfs, numerator: dfs, denominator: servePoints.length - dfUnknown, unresolved: dfUnknown },
    );

    const serveSpeeds = match.points
      .flatMap((p) => p.shots)
      .filter((sh) => sh.role === "serve" && ownShot(sh) && !sh.netFault && sh.landing?.call !== "out");
    const measured = serveSpeeds.filter((sh) => sh.speedKmh !== null);
    push(
      "avg_serve_speed",
      measured.length === 0
        ? { kind: "unavailable", reason: "demo_serve_speed_missing" }
        : {
            kind: "reference",
            value: measured.reduce((a, sh) => a + (sh.speedKmh ?? 0), 0) / measured.length,
            numerator: null,
            denominator: measured.length,
            unresolved: serveSpeeds.length - measured.length,
          },
    );

    const receivePoints = match.points.filter(
      (p) => p.server && p.server.side !== s && !(isResolved(p) && p.terminalCause === "double_fault")
        && (playerId === null || p.shots.some((shot) => shot.role === "return" && ownShot(shot))),
    );
    const returnKnown = receivePoints.filter((p) => isResolved(p) && p.shots.some((sh) => sh.role === "return"));
    const returnErrors = returnKnown.filter((p) => {
      const ret = p.shots.find((sh) => sh.role === "return");
      return ret && p.shots.at(-1) === ret && p.winner?.side !== s;
    }).length;
    push("return_error_rate", playerId !== null && returnKnown.length === 0 ? { kind: "unavailable", reason: "designated_receiver_unknown" } : {
      kind: "reference",
      value: ratio(returnErrors, returnKnown.length),
      numerator: returnErrors,
      denominator: returnKnown.length,
      unresolved: receivePoints.length - returnKnown.length,
    });

    // Serves in to this side (or to this player, as its return's hitter) that came back.
    // Every serve in has a return in the demo; one that ended the point lost is not in play.
    const returns = match.points.flatMap((p) => {
      const ret = p.shots.find((shot) => shot.role === "return");
      return p.server && p.server.side !== s && ret && ownShot(ret) ? [{ point: p, last: p.shots.at(-1) === ret }] : [];
    });
    const returnsKnown = returns.filter(({ point, last }) => !last || point.winner !== null);
    const inPlay = returnsKnown.filter(({ point, last }) => !last || point.winner?.side === s).length;
    const returnsConfirmed = returnsKnown.length === returns.length && returns.every(({ point, last }) => !last || isResolved(point));
    const inPlayRate = { value: inPlay / returnsKnown.length, numerator: inPlay, denominator: returnsKnown.length };
    push("return.in_play_rate", returnsKnown.length === 0
      ? { kind: "unavailable", reason: "designated_receiver_unknown" }
      : returnsConfirmed
        ? { kind: "confirmed", ...inPlayRate }
        : { kind: "reference", ...inPlayRate, unresolved: returns.length - returnsKnown.length });

    const lengths = match.points.map((p) => p.rallyLength).filter((v): v is number => v !== null);
    push("avg_rally_length", {
      kind: "confirmed",
      value: lengths.reduce((a, b) => a + b, 0) / Math.max(lengths.length, 1),
      numerator: null,
      denominator: lengths.length,
    });

    const lossPoints = playerId === null ? match.points : match.points.filter((p) => {
      const shot = p.shots.at(-1);
      return shot !== undefined && ownShot(shot);
    });
    const netErrors = lossPoints.filter((p) => isResolved(p) && p.terminalCause === "net_error" && p.winner.side !== s).length;
    push("net_errors", {
      kind: "reference",
      value: netErrors,
      numerator: netErrors,
      denominator: lossPoints.filter(isResolved).length,
      unresolved: lossPoints.filter((p) => !isResolved(p)).length,
    });

    const rallyShots = match.points
      .flatMap((p) => p.shots)
      .filter((sh) => sh.role !== "serve" && ownShot(sh) && !sh.netFault);
    const clear = rallyShots.filter((sh) => sh.netClearanceM !== null);
    push("avg_net_clearance", {
      kind: "reference",
      value: clear.reduce((a, sh) => a + (sh.netClearanceM ?? 0), 0) / Math.max(clear.length, 1),
      numerator: null,
      denominator: clear.length,
      unresolved: rallyShots.length - clear.length,
    });

    push("volley_winner_rate", {
      kind: "unavailable",
      reason: "demo_volley_outcome_missing",
    });
  }
  return cells;
}

const LOSS_CAUSES: TerminalCause[] = ["net_error", "out_long", "out_wide", "out_both", "double_fault", "unreturned", "winner", "other"];

export function computePointEndings(points: Point[], filledWinners: ReadonlySet<string> = new Set()): PointEndings {
  const losses = points.filter((p) => p.winner && p.terminalCause !== "unknown");
  const confirmed = losses.filter(isResolved);
  function estimate(side: SideId, cause: TerminalCause): PracticalMetricEvidence {
    const sample = losses.filter((p) => p.winner?.side !== side);
    const estimatedCount = sample.filter((p) => p.winner?.status === "estimated").length;
    const numerator = sample.filter((p) => p.terminalCause === cause).length;
    return {
      version: "ledger_practical.v2", value: sample.length > 0 ? numerator : null,
      numerator, denominator: sample.length, candidateCount: points.length,
      unknownCount: points.filter((p) => !p.winner || (p.winner.side !== side && p.terminalCause === "unknown")).length,
      estimatedCount, bySource: estimatedCount ? { inferred_winner: estimatedCount } : {},
      measurementSum: null,
    };
  }
  // A filled winner includes one side in the loss population and excludes the other.
  const filledCount = points.filter((p) => filledWinners.has(p.id)).length;
  const confirmedCount = (side: SideId, cause: TerminalCause) => confirmed.length > 0
    ? confirmed.filter((p) => p.terminalCause === cause && p.winner.side !== side).length
    : null;
  return {
    causes: LOSS_CAUSES.map((cause) => {
      const practical = { A: estimate("A", cause), B: estimate("B", cause) };
      return {
        estimatedInputCount: { A: filledCount, B: filledCount },
        ...(filledCount > 0 && { estimatedInputBreakdown: { A: winnerInputs(filledCount), B: winnerInputs(filledCount) } }),
        cause, practical, lost: { A: practical.A.value, B: practical.B.value },
        confirmedLost: { A: confirmedCount("A", cause), B: confirmedCount("B", cause) },
      };
    }),
    excludedPoints: points.length - confirmed.length,
  };
}

// --- Insights ---------------------------------------------------------------

function metric(match: MatchDetail, id: string, s: SideId): MetricValue {
  const cell = match.metrics.find((m) => m.metricId === id && m.side === s && m.condition === null);
  if (!cell) throw new Error(`metric ${id} for side ${s} is missing`);
  return cell.value;
}

function pct(v: number) {
  return `${Math.round(v * 100)}%`;
}

function buildInsights(match: MatchDetail): Insight[] {
  const insights: Insight[] = [];
  for (const s of ["A", "B"] as const) {
    const first = metric(match, "first_serve_in_rate", s);
    const net = metric(match, "net_errors", s);
    const ret = metric(match, "return_error_rate", s);

    if (first.kind === "confirmed" && first.value >= 0.66) {
      insights.push({
        id: `${s}-serve`,
        side: s,
        tone: "strength",
        title: "1stサーブが安定していました",
        body: `1stサーブは${first.denominator}本中${first.numerator}本（${pct(first.value)}）入り、サービスゲームの土台になっていました。`,
        support: "strong",
        evidence: { metricIds: ["first_serve_in_rate"], link: { view: "court", query: { side: s, role: "serve" } } },
      });
    } else if (first.kind === "confirmed") {
      insights.push({
        id: `${s}-serve`,
        side: s,
        tone: "issue",
        title: "1stサーブの確率を上げたい",
        body: `1stサーブの成功は${pct(first.value)}でした。2ndサーブからのポイントが増え、相手に攻められる場面につながっています。`,
        support: "strong",
        evidence: { metricIds: ["first_serve_in_rate"], link: { view: "court", query: { side: s, role: "serve" } } },
      });
    }

    if (net.kind === "reference" && net.value >= 5) {
      insights.push({
        id: `${s}-net`,
        side: s,
        tone: "issue",
        title: "ネットミスでの失点が目立ちます",
        body: `勝敗が確定したポイントのうち${net.value}ポイントをネットミスで失いました。勝敗が確定していないポイントが${net.unresolved}あるため、実際はもう少し多い可能性があります。`,
        support: "moderate",
        evidence: { metricIds: ["net_errors", "avg_net_clearance"], link: { view: "points", query: { cause: "net_error", loser: s } } },
      });
    }

    const deep = match.points
      .flatMap((p) => p.shots)
      .filter((sh) => sh.role === "rally" && sh.hitter.side === s && sh.landing?.call === "in");
    const deepShare = deep.filter((sh) => sh.landing && depthZone(Math.abs(sh.landing.y)) === "deep").length / Math.max(deep.length, 1);
    insights.push({
      id: `${s}-depth`,
      side: s,
      tone: "practice",
      title: deepShare >= 0.45 ? "深いボールで押し込めています" : "ラリーのボールをもう一段深く",
      body:
        deepShare >= 0.45
          ? `ラリーで入ったボールの${pct(deepShare)}がベースライン寄りに落ちていました。この深さを保ちながら、コースの打ち分けを増やすと次の一手になります。`
          : `ラリーで入ったボールのうち、ベースライン寄りに落ちたのは${pct(deepShare)}でした。中間に浅く入ったボールから前衛に狙われやすいので、深さを意識した練習をおすすめします。`,
      support: deep.length >= 30 ? "moderate" : "weak",
      evidence: { metricIds: [], link: { view: "court", query: { side: s, role: "rally" } } },
    });

    if (ret.kind === "reference" && ret.value >= 0.2) {
      insights.push({
        id: `${s}-return`,
        side: s,
        tone: "issue",
        title: "レシーブで先に崩れています",
        body: `レシーブのミスが${ret.denominator}本中${ret.numerator}本（${pct(ret.value)}）ありました。まず確実に返す配球を決めておくと安定します。`,
        support: "moderate",
        evidence: { metricIds: ["return_error_rate"], link: { view: "court", query: { side: s, role: "return" } } },
      });
    }
  }
  return insights;
}

const generations = new Map<string, DemoGeneration>();

function demoGeneration(spec: DemoSpec, requested: EstimationMode): DemoGeneration {
  const key = `${spec.id}:${requested}`;
  const saved = generations.get(key);
  if (saved) return saved;
  const result = buildMatch(spec, requested);
  generations.set(key, result);
  return result;
}

function findGeneration(matchId: string, mode: EstimationMode) {
  const spec = DEMO_SPECS.find(({ id }) => id === matchId);
  return spec && demoGeneration(spec, mode);
}

export function demoMatches(mode: EstimationMode = "best_estimate"): MatchDetail[] {
  return DEMO_SPECS.map((spec) => demoGeneration(spec, mode).match);
}

/** The demo match's `/shots` response in one page, or null for an unknown match. */
export function demoShotPage(matchId: string, mode: EstimationMode = "best_estimate"): ShotPage | null {
  return findGeneration(matchId, mode)?.shots ?? null;
}

export function demoPositionPage(matchId: string, offset: number, limit: number, mode: EstimationMode = "best_estimate"): PositionPage | null {
  const data = findGeneration(matchId, mode)?.positions;
  return data ? { ...data, offset, limit, positions: data.positions.slice(offset, offset + limit) } : null;
}

export function demoServeAnalysis(matchId: string, mode: EstimationMode = "best_estimate"): ServeAnalysis | null {
  return findGeneration(matchId, mode)?.serves ?? null;
}
