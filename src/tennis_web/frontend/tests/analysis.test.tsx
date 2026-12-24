import assert from "node:assert/strict";
import test from "node:test";
import { renderToStaticMarkup } from "react-dom/server";

import { DataNotes } from "../src/components/analysis/data-notes";
import { FormSection } from "../src/components/analysis/form-section";
import { FormationSection } from "../src/components/analysis/formation-section";
import { GameFlow } from "../src/components/analysis/game-flow";
import { Insights } from "../src/components/analysis/insights";
import { KeyNumbers } from "../src/components/analysis/key-numbers";
import { Losses } from "../src/components/analysis/losses";
import { MatchHeader } from "../src/components/analysis/match-header";
import { PressureSection } from "../src/components/analysis/pressure-section";
import { SECTION_VIEWS, UPCOMING_SLOTS } from "../src/components/analysis/match-analysis";
import { PlayerSwitcher } from "../src/components/analysis/player-bar";
import { ServeSection } from "../src/components/analysis/serve-section";
import { ShotGrid } from "../src/components/analysis/shot-grid";
import { formationKeyText } from "../src/lib/analysis/formation";
import { cellShare, KEY_NUMBER_IDS, KEY_NUMBERS, keyNumbers, playerCell } from "../src/lib/analysis/key-numbers";
import { buildAnalysisPage, type AnalysisPage } from "../src/lib/analysis/page-model";
import { DEPTH_ZONES, placement } from "../src/lib/analysis/placement";
import {
  nameToRemember, playerCards, queryWith, relation, rememberedPlayer, resolveSelection, type PlayerCard,
} from "../src/lib/analysis/players";
import { OWN_ERROR_KINDS, ownErrors, pointFinish } from "../src/lib/analysis/point-finish";
import { RALLY_BUCKETS } from "../src/lib/analysis/pressure";
import { ANALYSIS_SECTIONS, defineSections, IMPLEMENTED_SECTIONS, isUpcoming, sectionAnchor } from "../src/lib/analysis/sections";
import { serveSummary } from "../src/lib/analysis/serves";
import { shotGrid, trimGrid, type GridCell, type ShotGrid as ShotGridModel } from "../src/lib/analysis/shot-grid";
import { shareRatio, shareText, SMALL_SAMPLE, type Share } from "../src/lib/analysis/small-sample";
import { ANALYSIS_STROKES, CONTACT_ZONES, shotMetricTable } from "../src/lib/contract/shot-analysis";
import type { MatchDetail, MatchSide, MetricCell, Point, PlayerRef, ServeAnalysisRow, ServeSide } from "../src/lib/contract/types";
import { demoMatches, demoPositionPage, demoServeAnalysis, demoShotPage } from "../src/lib/demo/generate";
import { demoShotPosePage } from "../src/lib/demo/shot-poses";

const matches = demoMatches();

function pageOf(match: MatchDetail): AnalysisPage {
  const shots = demoShotPage(match.id);
  const serves = demoServeAnalysis(match.id);
  const positions = demoPositionPage(match.id, 0, 100_000);
  const shotPoses = demoShotPosePage(match.id, 0, 100_000);
  assert.ok(shots && serves && positions && shotPoses);
  return buildAnalysisPage({ match, shotRows: shots.shots, shotTable: shotMetricTable(match), serves, positions, shotPoses });
}
const pages = matches.map(pageOf);

// ---- Small samples ---------------------------------------------------------

test("a share below ten items is written as a count, from ten on as a percentage, and not at all for none", () => {
  assert.equal(SMALL_SAMPLE, 10);
  assert.equal(shareText({ n: 0, m: 0 }, "本"), null);
  assert.deepEqual(shareText({ n: 8, m: 3 }, "本"), { kind: "count", text: "8本中3本" });
  assert.deepEqual(shareText({ n: 9, m: 9 }, "点"), { kind: "count", text: "9点中9点" });
  assert.deepEqual(shareText({ n: 10, m: 3 }, "本"), { kind: "percent", text: "30%", value: 0.3 });
  assert.equal(shareText({ n: 35, m: 12 }, "点")?.text, "34%");
  assert.equal(shareRatio({ n: 9, m: 3 }), null);
  assert.equal(shareRatio({ n: 20, m: 5 }), 0.25);
  for (const bad of [{ n: 3, m: 4 }, { n: -1, m: 0 }, { n: 2.5, m: 1 }]) {
    assert.throws(() => shareText(bad, "本"), /Invalid share/);
  }
});

// ---- Players, the remembered name and the URL ------------------------------

const ref = (id: string, displayName: string, nameIsPlaceholder = false, role: PlayerRef["role"] = null): PlayerRef =>
  ({ id, displayName, nameIsPlaceholder, role }) as PlayerRef;
const side = (id: "A" | "B", players: PlayerRef[]): MatchSide => ({ id, label: `ペア${id}`, labelIsPlaceholder: true, players }) as MatchSide;

test("players are listed pair A then pair B in roster order, and a placeholder name is never shown", () => {
  const players = [
    ref("p-b2", "p-b2", true), ref("p-a1", "𠮷田", false, "front"), ref("p-b1", "p-b1", true, "back"), ref("p-a2", "佐藤"),
  ];
  const cards = playerCards(players, [side("A", [players[1], players[3]]), side("B", [players[2], players[0]])]);
  assert.deepEqual(cards.map(({ id, side, slot, name, initial }) => [id, side, slot, name, initial]), [
    ["p-a1", "A", 1, "𠮷田", "𠮷"],
    ["p-a2", "A", 2, "佐藤", "佐"],
    ["p-b1", "B", 1, "ペアBの後衛", "B1"],
    ["p-b2", "B", 2, "ペアBの選手2", "B2"],
  ]);
  assert.equal(cards.some(({ name }) => name.startsWith("p-")), false);
  assert.equal(nameToRemember(cards[0]), "𠮷田");
  assert.equal(nameToRemember(cards[2]), null);
  assert.deepEqual(cards.map((card) => relation(cards[0], card)), ["self", "partner", "opponent", "opponent"]);
  assert.throws(() => playerCards([players[0], players[0]], []), /listed twice/);
  assert.throws(() => playerCards([ref("p-x", " ")], []), /empty registered name/);
});

test("the page opens on the URL's player, else on the remembered name, and otherwise asks", () => {
  const cards = pages[0].players;
  const [first, second] = cards;
  assert.deepEqual(resolveSelection(cards, second.id, first.name), { state: "selected", playerId: second.id, source: "url" });
  assert.deepEqual(resolveSelection(cards, "nobody", first.name), { state: "choosing", reason: "unknown-player" });
  assert.deepEqual(resolveSelection(cards, null, undefined), { state: "resolving" });
  assert.deepEqual(resolveSelection(cards, null, first.name), { state: "selected", playerId: first.id, source: "remembered" });
  assert.deepEqual(resolveSelection(cards, null, "別の人"), { state: "choosing", reason: "no-choice" });
  assert.deepEqual(resolveSelection(cards, null, null), { state: "choosing", reason: "no-choice" });
});

test("a remembered name selects only an exact, unique, registered name", () => {
  const card = (id: string, name: string, isPlaceholder = false): PlayerCard =>
    ({ id, side: "A", slot: 1, name, isPlaceholder, role: null, initial: name[0] });
  assert.equal(rememberedPlayer([card("1", "田中"), card("2", "田中 太郎")], "田中"), "1");
  assert.equal(rememberedPlayer([card("1", "田中"), card("2", "田中")], "田中"), null);
  assert.equal(rememberedPlayer([card("1", "ペアAの前衛", true)], "ペアAの前衛"), null);
  assert.equal(rememberedPlayer([card("1", "田中")], " 田中"), null);
});

test("the same registered player is remembered across the demo matches", () => {
  const [one, two] = pages;
  const name = nameToRemember(one.players[0]);
  assert.ok(name);
  const selection = resolveSelection(two.players, null, name);
  assert.equal(selection.state, "selected");
  assert.equal(two.players.find(({ id }) => selection.state === "selected" && id === selection.playerId)?.name, name);
});

test("query updates keep the other parameters and drop removed ones", () => {
  assert.equal(queryWith("?player=a&point=p1&shot=s1", { player: "b" }), "?player=b&point=p1&shot=s1");
  assert.equal(queryWith("?player=a&point=p1&shot=s1", { point: null, shot: null }), "?player=a");
  assert.equal(queryWith("", { point: "p 3" }), "?point=p+3");
  assert.equal(queryWith("?player=a", { player: null }), "");
});

test("the switcher is one radio group with one tab stop on the selected player", () => {
  const { players } = pages[0];
  const html = renderToStaticMarkup(<PlayerSwitcher players={players} selected={players[1]} onSelect={() => {}} />);
  assert.match(html, /role="radiogroup" aria-label="振り返る選手"/);
  const radios = [...html.matchAll(/<button[^>]*role="radio"[^>]*>/g)].map(([tag]) => tag);
  assert.equal(radios.length, 4);
  assert.deepEqual(radios.map((tag) => /aria-checked="true"/.test(tag)), [false, true, false, false]);
  assert.deepEqual(radios.map((tag) => /tabindex="0"/i.test(tag)), [false, true, false, false]);
  for (const player of players) assert.ok(html.includes(player.name));
  assert.match(html, /パートナー/);
});

// ---- Point endings and the four key numbers --------------------------------

const point = (overrides: Partial<Point>): Point => {
  const base = matches[0].points.find((p) => p.shots.length >= 2 && p.winner && p.server)!;
  return { ...base, ...overrides };
};

test("an error belongs to the last hitter of the losing pair, a double fault to its server, a winner to the winning hitter", () => {
  const base = point({});
  const last = base.shots.at(-1)!;
  const loser = last.hitter.side!;
  const winner = loser === "A" ? "B" : "A";
  const lostBy = (cause: Point["terminalCause"]) => pointFinish(point({ terminalCause: cause, winner: { ...base.winner!, side: winner } }));
  assert.deepEqual([lostBy("net_error")?.kind, lostBy("net_error")?.by], ["error", last.hitter.playerId]);
  // The last hitter on the winning side hit a winner.
  const won = pointFinish(point({ terminalCause: "winner", winner: { ...base.winner!, side: loser } }));
  assert.deepEqual([won?.kind, won?.by], ["winner", last.hitter.playerId]);
  // A net error credited to the winning side's hitter has no erring player.
  assert.equal(pointFinish(point({ terminalCause: "net_error", winner: { ...base.winner!, side: loser } }))?.by, null);
  const df = pointFinish(point({ terminalCause: "double_fault", winner: { ...base.winner!, side: base.server!.side === "A" ? "B" : "A" } }));
  assert.deepEqual([df?.kind, df?.by], ["error", base.server!.playerId]);
  assert.equal(pointFinish(point({ terminalCause: "unknown" })), null);
  assert.equal(pointFinish(point({ winner: null })), null);
});

test("key numbers are the player cells of the match, with the receive miss as the complement of returns in play", () => {
  assert.deepEqual(KEY_NUMBERS.map(({ id }) => id), [...KEY_NUMBER_IDS]);
  assert.deepEqual(KEY_NUMBERS.map(({ label }) => label), ["1stサーブの確率", "サーブ時の得点率", "レシーブミス率", "失点のうち自分のミス"]);
  let compared = 0;
  for (const match of matches) for (const card of playerCards(match.players, match.sides)) {
    const values = keyNumbers(match, card.id, card.side);
    for (const [id, metricId, complement] of [
      ["first_serve_in", "serve.first_in_rate", false],
      ["serve_points_won", "serve.point_win_rate", false],
      ["return_miss", "return.in_play_rate", true],
    ] as const) {
      const cell = playerCell(match, metricId, card.id);
      assert.ok(cell, `${match.id} ${card.id} ${metricId}`);
      const value = values[id];
      if (cell.value.kind === "unavailable") {
        assert.equal(value, null);
        continue;
      }
      assert.ok(value);
      assert.equal(value.n, cell.value.denominator);
      assert.equal(value.m, complement ? cell.value.denominator! - cell.value.numerator! : cell.value.numerator);
      compared++;
    }
  }
  assert.ok(compared >= matches.length * 4 * 2);
});

test("the own-error share counts the player's errors among the pair's attributable lost points", () => {
  for (const match of matches) for (const card of playerCards(match.players, match.sides)) {
    const value = keyNumbers(match, card.id, card.side).own_error_share;
    // Recount from the points without the helpers.
    const lost = match.points.filter((p) => {
      const finish = pointFinish(p);
      return finish && finish.loser === card.side && (finish.kind !== "error" || finish.by !== null);
    });
    const own = lost.filter((p) => pointFinish(p)?.kind === "error" && pointFinish(p)?.by === card.id);
    if (lost.length === 0) assert.equal(value, null);
    else assert.deepEqual([value?.n, value?.m], [lost.length, own.length]);
    const errors = ownErrors(match.points, card.id, card.side);
    assert.equal(OWN_ERROR_KINDS.reduce((sum, kind) => sum + errors.byKind[kind].length, 0), own.length);
  }
  assert.equal(ownErrors(matches[0].points, "nobody", null).lostPoints, null);
});

test("a rate cell whose counts disagree with its value is rejected; an empty or unavailable one has no value", () => {
  const cell: MetricCell = {
    metricId: "serve.first_in_rate", side: null, playerId: "p", condition: null, evidence: null,
    value: { kind: "confirmed", value: 0.5, numerator: 5, denominator: 10 },
  };
  assert.deepEqual(cellShare(cell), { n: 10, m: 5, estimated: false });
  assert.deepEqual(cellShare(cell, true), { n: 10, m: 5, estimated: false });
  assert.equal(cellShare({ ...cell, value: { kind: "reference", value: 0.3, numerator: 3, denominator: 10, unresolved: 1 } })?.estimated, true);
  assert.throws(() => cellShare({ ...cell, value: { ...cell.value, value: 0.6 } as MetricCell["value"] }), /its counts give 5\/10/);
  assert.equal(cellShare({ ...cell, value: { kind: "unavailable", reason: "x" } }), null);
  assert.equal(cellShare({ ...cell, value: { kind: "confirmed", value: 0, numerator: 0, denominator: 0 } }), null);
  assert.equal(cellShare(null), null);
});

test("a key number from fewer than ten items shows a count and no comparison mark", () => {
  const page = pages[0];
  const player = page.players[0];
  const small: AnalysisPage = {
    ...page,
    byPlayer: Object.fromEntries(Object.entries(page.byPlayer).map(([id, analysis]) => [id, {
      ...analysis,
      keyNumbers: { first_serve_in: { n: 8, m: 3, estimated: false }, serve_points_won: { n: 12, m: 6, estimated: false }, return_miss: null, own_error_share: null },
    }])),
  };
  const html = renderToStaticMarkup(<KeyNumbers page={small} player={player} />);
  assert.match(html, /8本中3本/);
  assert.match(html, />50%</);
  assert.doesNotMatch(html, /レシーブミス率|失点のうち自分のミス/);
  // Only the twelve-point number places marks: one per player.
  assert.equal(html.match(/data-relation=/g)?.length, 4);
  // No value used an estimate, so the section has no estimate marker.
  assert.doesNotMatch(html, /推定を含む/);
});

// ---- Shots by stroke and zone ----------------------------------------------

test("the grid holds every stroke and zone of the player and agrees with the saved cells", () => {
  for (const match of matches) {
    const table = shotMetricTable(match);
    const rows = demoShotPage(match.id)!.shots;
    assert.ok(table);
    for (const card of playerCards(match.players, match.sides)) {
      const grid = shotGrid(table, rows, card.id);
      assert.deepEqual(grid.rows.map(({ zone }) => zone), [...CONTACT_ZONES]);
      for (const { cells } of grid.rows) {
        assert.deepEqual(cells.map(({ stroke }) => stroke), [...ANALYSIS_STROKES]);
        for (const cell of cells) {
          assert.equal(cell.shots.length, cell.n);
          assert.equal(cell.shots.filter(({ miss }) => miss).length, cell.m);
          // Misses come first in the drawer.
          assert.deepEqual(cell.shots.map(({ miss }) => miss), [...cell.shots.map(({ miss }) => miss)].sort((a, b) => Number(b) - Number(a)));
        }
      }
      assert.equal(grid.total, grid.rows.flatMap(({ cells }) => cells).reduce((sum, cell) => sum + cell.n, 0));
    }
  }
  const match = matches[0];
  const table = shotMetricTable(match)!;
  const rows = demoShotPage(match.id)!.shots;
  const player = playerCards(match.players, match.sides)[0];
  const grid = shotGrid(table, rows, player.id);
  const filled = grid.rows.flatMap(({ cells }) => cells).find((cell) => cell.n > 0)!;
  const without = rows.filter((row) => row.id !== filled.shots[0].shotId);
  assert.throws(() => shotGrid(table, without, player.id), /disagree with their miss rate/);
});

test("a grid cell under ten shots shows its count uncoloured, and an empty cell shows nothing", () => {
  const page = pages[0];
  const player = page.players.find(({ id }) => page.byPlayer[id].grid!.total > 0)!;
  const html = renderToStaticMarkup(<ShotGrid page={page} player={player} open={() => {}} />);
  const cells = page.byPlayer[player.id].grid!.rows.flatMap(({ cells }) => cells);
  for (const cell of cells) {
    const tag = new RegExp(`data-grid-cell="${cell.stroke}:${cell.zone}"`);
    if (cell.n === 0) assert.doesNotMatch(html, tag);
    else assert.match(html, tag);
  }
  const small = cells.find((cell) => cell.n > 0 && cell.n < 10);
  if (small) assert.ok(html.replace(/<[^>]*>/g, "").includes(`${small.n}本中${small.m}本`));
  assert.doesNotMatch(html, /—|算出不可/);
});

test("the grid leaves out the strokes and zones a player has no counted shot in, keeping their order", () => {
  const cell = (stroke: GridCell["stroke"], zone: GridCell["zone"], n: number): GridCell => ({ stroke, zone, n, m: 0, estimated: false, shots: [] });
  const full: ShotGridModel = {
    rows: CONTACT_ZONES.map((zone) => ({ zone, cells: ANALYSIS_STROKES.map((stroke) => cell(stroke, zone, 0)) })),
    estimated: false, total: 5,
  };
  full.rows[1].cells[3] = cell(ANALYSIS_STROKES[3], CONTACT_ZONES[1], 2);
  full.rows[4].cells[0] = cell(ANALYSIS_STROKES[0], CONTACT_ZONES[4], 3);
  const trimmed = trimGrid(full);
  assert.deepEqual(trimmed.rows.map(({ zone }) => zone), [CONTACT_ZONES[1], CONTACT_ZONES[4]]);
  for (const row of trimmed.rows) assert.deepEqual(row.cells.map(({ stroke }) => stroke), [ANALYSIS_STROKES[0], ANALYSIS_STROKES[3]]);
  assert.equal(trimmed.total, 5);
  assert.throws(() => trimGrid({ ...full, total: 0 }), /empty grid/);

  for (const page of pages) {
    for (const player of page.players) {
      const grid = page.byPlayer[player.id].grid!;
      if (grid.total === 0) continue;
      const html = renderToStaticMarkup(<ShotGrid page={page} player={player} open={() => {}} />);
      const played = ANALYSIS_STROKES.filter((stroke) => grid.rows.some(({ cells }) => cells.some((c) => c.stroke === stroke && c.n > 0)));
      const zones = CONTACT_ZONES.filter((zone) => grid.rows.find((row) => row.zone === zone)!.cells.some((c) => c.n > 0));
      assert.equal(html.match(/<th scope="col"/g)!.length, played.length + 1, `${page.match.id} ${player.id}`);
      assert.equal(html.match(/<th scope="row"/g)!.length, zones.length, `${page.match.id} ${player.id}`);
    }
  }
});

// ---- Today's three, formations and pressure --------------------------------

test("今日の3つ links each card to its section and renders nothing without a card", () => {
  const withCards = pages.flatMap((page) => page.players.map((player) => ({ page, player }))).filter(({ page, player }) => page.byPlayer[player.id].insights.length > 0);
  assert.ok(withCards.length > 0);
  for (const { page, player } of withCards) {
    const cards = page.byPlayer[player.id].insights;
    const html = renderToStaticMarkup(<Insights insights={cards} player={player} open={() => {}} jump={() => {}} />);
    assert.match(html, new RegExp(`今日の${cards.length}つ`));
    for (const card of cards) {
      assert.match(html, new RegExp(`href="#${sectionAnchor(card.section)}"`));
      assert.ok(html.includes(card.figure));
    }
  }
  assert.equal(renderToStaticMarkup(<Insights insights={[]} player={pages[0].players[0]} open={() => {}} jump={() => {}} />), "");
});

test("配置と打球 shows the largest arrangements and any marked one, the rest behind ほかの配置", () => {
  for (const page of pages) {
    for (const player of page.players) {
      const formation = page.byPlayer[player.id].formation!;
      const html = renderToStaticMarkup(<FormationSection page={page} player={player} open={() => {}} />);
      const shown = [...html.matchAll(/data-formation="([^"]+)"/g)].map(([, key]) => key);
      const keys = formation.groups.map(({ key }) => formationKeyText(key));
      assert.deepEqual(shown.slice(0, 4), keys.slice(0, 4));
      for (const mark of [formation.mostMisses, formation.courseSkew?.key]) if (mark) assert.ok(shown.includes(mark), `${page.match.id} ${player.id} ${mark}`);
      assert.equal(/ほかの配置（/.test(html), shown.length < keys.length);
      assert.equal(html.match(/>ミスが多い配置</g)?.length ?? 0, formation.mostMisses ? 1 : 0);
      assert.equal(html.match(/が多い配置</g)?.length ?? 0, (formation.mostMisses ? 1 : 0) + (formation.courseSkew ? 1 : 0));
    }
  }
  const page = pages[0];
  const none: AnalysisPage = { ...page, byPlayer: Object.fromEntries(Object.entries(page.byPlayer).map(([id, analysis]) => [id, { ...analysis, formation: null }])) };
  assert.match(renderToStaticMarkup(<FormationSection page={none} player={page.players[0]} open={() => {}} />), /位置の記録がありません/);
});

test("重要ポイント and rally shares under ten points show a count without a bar", () => {
  const page = pages[0];
  const player = page.players[0];
  const analysis = page.byPlayer[player.id];
  const small: AnalysisPage = {
    ...page,
    byPlayer: { ...page.byPlayer, [player.id]: { ...analysis, pressure: {
      ...analysis.pressure,
      ownErrors: { important: { n: 7, m: 2, pointIds: ["x", "y"] }, normal: { n: 40, m: 6, pointIds: [] } },
    } } },
  };
  const html = renderToStaticMarkup(<PressureSection page={small} player={player} open={() => {}} />);
  const text = html.replace(/<[^>]*>/g, "");
  assert.ok(text.includes("7点中2点"));
  assert.ok(text.includes("15%") && text.includes("40点中6点"));
  // One bar for the 40 normal points, none for the seven important ones.
  const important = html.slice(html.indexOf('data-share="pressure-important"'), html.indexOf('data-share="pressure-normal"'));
  assert.doesNotMatch(important, /width:/);
  for (const { id } of RALLY_BUCKETS) assert.match(html, new RegExp(`data-share="rally-${id}"`));
});

// ---- Serves and placement --------------------------------------------------

test("serve sides count first serves without lets and each served point once, and add up to the key numbers", () => {
  for (const match of matches) {
    const rows = demoServeAnalysis(match.id)!.serves;
    for (const card of playerCards(match.players, match.sides)) {
      const summary = serveSummary(rows, card.id);
      const own = rows.filter((row) => row.practicalPopulation?.playerId === card.id);
      const firsts = own.filter((row) => row.serveNumber === 1 && row.practicalPopulation!.result !== null
        && row.practicalPopulation!.result !== "let");
      const sum = (part: "firstIn" | "won") => ({
        n: summary.sides.deuce[part].n + summary.sides.ad[part].n + summary.unknownSide[part].n,
        m: summary.sides.deuce[part].m + summary.sides.ad[part].m + summary.unknownSide[part].m,
      });
      assert.equal(sum("firstIn").n, firsts.length);
      assert.equal(summary.unknownSide.firstIn.n, firsts.filter((row) => row.practicalPopulation!.serveSide === null).length);
      const points = new Set(own.filter((row) => row.pointId !== null && row.practicalPopulation!.pointOutcome !== null
        && row.practicalPopulation!.result !== "let").map((row) => row.pointId));
      assert.equal(sum("won").n, points.size);
      // The key numbers read the same serves as the section (#4838).
      const key = keyNumbers(match, card.id, card.side);
      if (firsts.length > 0) assert.deepEqual([key.first_serve_in?.n, key.first_serve_in?.m], [sum("firstIn").n, sum("firstIn").m], `${match.id} ${card.id} first serve`);
      if (points.size > 0) assert.deepEqual([key.serve_points_won?.n, key.serve_points_won?.m], [sum("won").n, sum("won").m], `${match.id} ${card.id} serve points`);
      assert.equal(summary.attempts, own.length);
      // Landings face up: every serve lands beyond the net.
      for (const landing of summary.landings) assert.ok(landing.y > 0, `${match.id} ${landing.shotId}`);
    }
  }
  const row = demoServeAnalysis(matches[0].id)!.serves.find((r) => r.pointId !== null && r.practicalPopulation?.pointOutcome)!;
  const population = row.practicalPopulation!;
  const twin: ServeAnalysisRow = { ...row, id: "twin", practicalPopulation: { ...population, pointOutcome: population.pointOutcome === "won" ? "lost" : "won" } };
  assert.throws(() => serveSummary([row, twin], population.playerId!), /disagree on its side or outcome/);
});

test("a point's 1st serve is the one the server marks, whatever number the serves show", () => {
  const row = demoServeAnalysis(matches[0].id)!.serves.find((r) => r.pointId !== null && r.landing !== null
    && r.practicalPopulation?.playerId && r.practicalPopulation.pointOutcome)!;
  const population = row.practicalPopulation!;
  const playerId = population.playerId!;
  type Result = "in" | "fault" | null;
  const serve = (result: Result, marked: boolean, serveSide: ServeSide | null = "deuce", shown: string | null = playerId): ServeAnalysisRow => ({
    ...row, id: `${result}-${marked}-${serveSide}`, serveNumber: 1, practicalPopulation: {
      ...population, playerId: shown, result, serveSide, firstServe: marked && result !== null ? { playerId, result } : null,
    },
  });
  const none = { n: 0, m: 0 };
  const cases: [string, ServeAnalysisRow[], { deuce: Share; unknown: Share }][] = [
    ["the first result is unknown and the rate uses the next one", [serve(null, false), serve("in", true)], { deuce: { n: 1, m: 1 }, unknown: none }],
    ["the first result is unknown and the next number is not usable", [serve(null, false), serve("in", false, null)], { deuce: none, unknown: none }],
    ["a fault, then a serve in with the same number: a conflict", [serve("fault", false), serve("in", false)], { deuce: none, unknown: none }],
    ["a fault, and the next number is not usable", [serve("fault", true), serve("in", false, null)], { deuce: { n: 1, m: 0 }, unknown: none }],
    ["the marked serve has no side", [serve("in", true, null)], { deuce: none, unknown: { n: 1, m: 1 } }],
    ["the contact disputes the server, but the rate counts the point", [serve("in", true, "deuce", null)], { deuce: { n: 1, m: 1 }, unknown: none }],
  ];
  for (const [name, rows, expected] of cases) {
    const { sides, unknownSide, landings } = serveSummary(rows, playerId);
    assert.deepEqual({ deuce: sides.deuce.firstIn, ad: sides.ad.firstIn, unknown: unknownSide.firstIn }, { ...expected, ad: none }, name);
    // Every serve with a result keeps its landing, counted or not.
    assert.equal(landings.length, rows.filter(({ practicalPopulation: p }) => p!.playerId !== null && p!.result !== null).length, name);
  }
});

test("a served point whose side one serve leaves unknown counts once on the side another serve gives", () => {
  // Meiji V6 p-12: the 1st serve's contact gives the deuce side, the 2nd serve's contact X is missing (#4838).
  const row = demoServeAnalysis(matches[0].id)!.serves.find((r) => r.pointId !== null && r.practicalPopulation?.pointOutcome
    && r.practicalPopulation.serveSide !== null && r.practicalPopulation.result !== "let")!;
  const population = row.practicalPopulation!;
  const side = population.serveSide!;
  const other = side === "deuce" ? "ad" : "deuce";
  const unknown: ServeAnalysisRow = { ...row, id: "unknown-side", serveNumber: 2, serveSide: null, serveSideMissingReason: "contact_x_missing",
    practicalPopulation: { ...population, serveSide: null } };
  for (const rows of [[row, unknown], [unknown, row]]) {
    const summary = serveSummary(rows, population.playerId!);
    assert.equal(summary.sides[side].won.n, 1, `${rows[0].id} first`);
    assert.equal(summary.sides[other].won.n, 0);
    assert.equal(summary.unknownSide.won.n, 0);
  }
  // Two known sides of one point still contradict each other.
  const opposite: ServeAnalysisRow = { ...unknown, id: "opposite", practicalPopulation: { ...population, serveSide: other } };
  for (const rows of [[row, opposite], [unknown, row, opposite]]) {
    assert.throws(() => serveSummary(rows, population.playerId!), /disagree on its side or outcome/);
  }
});

test("placement leaves out serves and splits the landings called in by depth", () => {
  for (const match of matches) {
    const rows = demoShotPage(match.id)!.shots;
    for (const card of playerCards(match.players, match.sides)) {
      const result = placement(rows, card.id);
      assert.equal(DEPTH_ZONES.reduce((sum, zone) => sum + result.depth[zone], 0), result.inCount);
      assert.equal(result.marks.filter((mark) => mark.call === "in").length, result.inCount);
      for (const mark of result.marks) assert.ok(mark.y > 0 || mark.call !== "in", `${match.id} ${mark.shotId}`);
    }
  }
});

test("a serve landing whose number is unknown is drawn as neither 1st nor 2nd, and the legend says so only then", () => {
  const page = pages[0];
  const player = page.players.find(({ id }) => page.byPlayer[id].serve.landings.length > 0)!;
  const analysis = page.byPlayer[player.id];
  const [landing] = analysis.serve.landings;
  const drawn = (serveNumber: 1 | 2 | null) => {
    const serve = { ...analysis.serve, landings: [{ ...landing, result: "in" as const, serveNumber }] };
    const html = renderToStaticMarkup(<ServeSection page={{ ...page, byPlayer: { ...page.byPlayer, [player.id]: { ...analysis, serve } } }} player={player} open={() => {}} />);
    // The mark follows the transparent press area of the only landing.
    return { fill: /fill="transparent"><\/circle><circle [^>]*fill="([^"]+)"/.exec(html)![1], legend: html.includes("1st・2nd不明") };
  };
  const [first, second, unknown] = [drawn(1), drawn(2), drawn(null)];
  assert.equal(new Set([first.fill, second.fill, unknown.fill]).size, 3);
  assert.deepEqual([first.legend, second.legend, unknown.legend], [false, false, true]);
});

// ---- The page model and its drawer links -----------------------------------

/** The first demo match with its last game's points, or the game itself, changed. */
function withLastGame(change: (points: Point[]) => Point[], keepGame = true): { page: AnalysisPage; ids: string[] } {
  const match = matches[0];
  const game = match.games.at(-1)!;
  assert.ok(game.isFinalGame);
  const own = change(match.points.filter((point) => point.gameIndex === game.index));
  const page = pageOf({
    ...match,
    games: keepGame ? match.games : match.games.slice(0, -1),
    points: match.points.map((point) => own.find(({ id }) => id === point.id) ?? point),
  });
  return { page, ids: own.map(({ id }) => id) };
}

test("the final game goes to 7: 3–3 and 4–3 are counts, and deuce starts at 6–6", () => {
  const before = [[3, 3], [4, 3], [5, 6], [6, 6], [7, 6], [6, 7]] as const;
  const scored = (points: Point[]) => points.slice(0, before.length).map((point, i): Point => ({
    ...point, server: { ...point.server!, side: "A" }, scoreBefore: { ...point.scoreBefore!, points: { A: before[i][0], B: before[i][1] } },
  }));
  const contexts = ({ page, ids }: ReturnType<typeof withLastGame>) => ids.map((id) => page.points.find((point) => point.id === id)!.context);
  assert.deepEqual(contexts(withLastGame(scored)), [
    "3-3", "4-3", "5-6", "デュース", "アドバンテージサーバー", "アドバンテージレシーバー",
  ].map((call) => `ファイナルゲーム · ${call}`));
  // Whether an unlisted game is the final game is not known, so its counts are not called.
  const [first, second] = contexts(withLastGame(scored, false));
  assert.match(first, /^第\d+ゲーム · 3-3$/);
  assert.match(second, /^第\d+ゲーム · 4-3$/);
  // A regular game is at deuce from 3–3.
  const regular = matches[0].points.find((point) => point.scoreBefore?.points.A === 3 && point.scoreBefore.points.B === 3
    && !matches[0].games.find(({ index }) => index === point.gameIndex)!.isFinalGame)!;
  assert.match(pages[0].points.find(({ id }) => id === regular.id)!.context, /^第\d+ゲーム · デュース$/);
});

test("試合の流れ draws every point once: those of an unknown or unlisted game are in a last column", () => {
  const dots = (page: AnalysisPage) => {
    const html = renderToStaticMarkup(<GameFlow page={page} player={page.players[0]} open={() => {}} />);
    const [listed, unplaced] = html.split('data-testid="flow-unplaced"');
    const ids = (part = "") => [...part.matchAll(/data-point-dot="([^"]+)"/g)].map(([, id]) => id);
    return { listed: ids(listed), unplaced: ids(unplaced), text: visibleText(html) };
  };
  for (const page of pages) {
    const drawn = dots(page);
    assert.deepEqual([drawn.listed.toSorted(), drawn.unplaced], [page.points.map(({ id }) => id).toSorted(), []]);
    assert.doesNotMatch(drawn.text, /確定できない/);
    // The dashed dots are explained only when a point has no known winner.
    assert.equal(drawn.text.includes("勝敗不明"), page.points.some(({ winnerSide }) => winnerSide === null));
  }
  const decided = { ...pages[0], points: pages[0].points.map((point) => ({ ...point, winnerSide: "A" as const })) };
  assert.doesNotMatch(dots(decided).text, /勝敗不明/);
  for (const { page, ids } of [
    withLastGame((points) => points.map((point) => ({ ...point, gameIndex: null, scoreBefore: null }))),
    withLastGame((points) => points, false),
  ]) {
    const drawn = dots(page);
    assert.deepEqual(drawn.unplaced, ids);
    assert.deepEqual([...drawn.listed, ...drawn.unplaced].toSorted(), page.points.map(({ id }) => id).toSorted());
    assert.match(drawn.text, /確定できない/);
  }
});

test("どう失点したか says there is no own error only when every ending is known", () => {
  const page = pages[0];
  const player = page.players[0];
  const text = (losses: Partial<AnalysisPage["byPlayer"][string]["losses"]>) => {
    const analysis = { ...page.byPlayer[player.id], losses: { lost: 0, kinds: [], unattributed: { all: 0, lost: 0 }, estimated: false, ...losses } };
    return visibleText(renderToStaticMarkup(<Losses page={{ ...page, byPlayer: { ...page.byPlayer, [player.id]: analysis } }} player={player} open={() => {}} />));
  };
  const known = text({ lost: 9 });
  assert.ok(known.includes(`この試合で${player.name}のミスで終わったポイントはありません。`));
  assert.ok(known.includes("ペアの失点 9点のうち自分のミス 0点") && !known.includes("終わり方"));
  // Every ending unknown: neither "no miss" nor "the pair lost 0 points" is known.
  const unknown = text({ unattributed: { all: 40, lost: 21 } });
  assert.doesNotMatch(unknown, /この試合で/);
  assert.ok(unknown.includes("終わり方がわからないポイントが40点あります"));
  assert.ok(unknown.includes("終わり方がわかったペアの失点 0点"));
  // A point with no known winner may be one more lost point, so the total is not stated as complete either.
  assert.ok(text({ lost: 27, unattributed: { all: 15, lost: 0 } }).includes("終わり方がわかったペアの失点 27点"));
});

test("every drawer link of every player opens a point of the page, and a linked shot is one of its shots", () => {
  for (const page of pages) {
    assert.deepEqual(Object.keys(page.byPlayer).sort(), page.players.map(({ id }) => id).sort());
    const points = new Map(page.points.map((p) => [p.id, p]));
    const check = (pointId: string, shotId: string | null, where: string) => {
      const found = points.get(pointId);
      assert.ok(found, `${page.match.id} ${where}: point ${pointId}`);
      if (shotId !== null) assert.ok(found.shots.some(({ id }) => id === shotId), `${page.match.id} ${where}: shot ${shotId}`);
    };
    for (const [playerId, analysis] of Object.entries(page.byPlayer)) {
      for (const cell of analysis.grid?.rows.flatMap(({ cells }) => cells) ?? []) {
        for (const shot of cell.shots) if (shot.pointId !== null) check(shot.pointId, shot.shotId, `grid ${playerId}`);
      }
      for (const landing of analysis.serve.landings) if (landing.pointId !== null) check(landing.pointId, landing.shotId, `serve ${playerId}`);
      for (const mark of analysis.placement.marks) if (mark.pointId !== null) check(mark.pointId, mark.shotId, `placement ${playerId}`);
      for (const { pointIds } of analysis.losses.kinds) for (const id of pointIds) check(id, null, `losses ${playerId}`);
      for (const group of analysis.formation?.groups ?? []) {
        for (const shot of group.shots) if (shot.pointId !== null) check(shot.pointId, shot.shotId, `formation ${playerId}`);
      }
      for (const share of Object.values(analysis.pressure.ownErrors)) for (const id of share.pointIds) check(id, null, `pressure ${playerId}`);
      for (const bucket of Object.values(analysis.pressure.rally)) for (const id of [...bucket.ownErrors, ...bucket.pointIds]) check(id, null, `rally ${playerId}`);
      for (const card of analysis.insights) for (const item of card.items ?? []) check(item.pointId, item.shotId, `insight ${playerId} ${card.rule}`);
      for (const id of analysis.pointIds) {
        check(id, null, `points ${playerId}`);
        assert.ok(points.get(id)!.players.includes(playerId));
      }
    }
  }
});

test("a match without a best estimate is marked strict-only, and the others are not", () => {
  const strictOnly = pages.filter(({ strictOnly }) => strictOnly).map(({ match }) => match.id);
  assert.deepEqual(strictOnly, matches.filter((m) => !m.bestEstimateAvailable).map(({ id }) => id));
  assert.ok(strictOnly.length > 0 && strictOnly.length < pages.length);
  // Strict still holds values read from the video (Meiji V6: every hitter), which the sections mark 「推定を含む」,
  // so the note says only that unknown values are not filled in (#4838).
  for (const page of pages) {
    const html = renderToStaticMarkup(<MatchHeader page={page} selected={page.players[0]} />);
    assert.equal(visibleText(html).includes("この試合は推定で補った集計がないため、わからない値を補わずに集計しています。"), page.strictOnly);
    assert.doesNotMatch(html, /確かめ/);
    const notes = visibleText(renderToStaticMarkup(<DataNotes page={page} player={page.players[0]} />));
    assert.ok(notes.includes("「推定を含む」の節は、映像から推定した値（打った人など）を含みます。"));
  }
});

// ---- The section registry --------------------------------------------------

test("sections run in the agreed order, each implemented one with a component and the upcoming ones as empty slots", () => {
  assert.deepEqual(ANALYSIS_SECTIONS.filter(isUpcoming), [], "フォームの違い was the last reserved place");
  assert.deepEqual(ANALYSIS_SECTIONS.map(({ id }) => id), [
    "flow", "key-numbers", "losses", "shots", "form", "formation", "pressure", "serve", "placement", "points",
  ]);
  assert.deepEqual(Object.keys(SECTION_VIEWS).sort(), IMPLEMENTED_SECTIONS.map(({ id }) => id).sort());
  assert.deepEqual(Object.keys(UPCOMING_SLOTS).sort(), ANALYSIS_SECTIONS.filter(isUpcoming).map(({ id }) => id).sort());
  assert.ok(Object.values(UPCOMING_SLOTS).every((slot) => slot === null));
  assert.equal(new Set(ANALYSIS_SECTIONS.map(({ id }) => sectionAnchor(id))).size, ANALYSIS_SECTIONS.length);
  assert.throws(() => defineSections([{ id: "flow", label: "a", chip: "a" }, { id: "flow", label: "b", chip: "b" }]), /registered twice/);
  assert.throws(() => defineSections([{ id: "Flow", label: "a", chip: "a" }]), /lowercase/);
  assert.throws(() => defineSections([{ id: "flow", label: "a", chip: " " }]), /chip label/);
});

// ---- フォームの違い ------------------------------------------------------------

const visibleText = (html: string) => html.replace(/<[^>]*>/g, " ");

test("フォームの違い draws a row per stroke the player hit, bands and dots as the rules give, and nothing the player does not read", () => {
  let bands = 0;
  let dots = 0;
  for (const page of pages) {
    assert.equal(page.form.available, true);
    for (const player of page.players) {
      const form = page.byPlayer[player.id].form!;
      const html = renderToStaticMarkup(<FormSection page={page} player={player} open={() => {}} />);
      assert.deepEqual([...html.matchAll(/data-form-row="([^"]+)"/g)].map(([, stroke]) => stroke), form.rows.map(({ stroke }) => stroke));
      const marks = form.rows.flatMap((row) => Object.values(row.features).flatMap((feature) => (feature ? [feature.success, feature.miss] : [])));
      const rowBands = marks.filter((m) => m.kind === "band").length;
      const missDots = marks.flatMap((m) => (m.kind === "dots" ? m.dots : [])).filter((dot) => dot.kind !== null).length;
      assert.equal(html.match(/data-form-band/g)?.length ?? 0, rowBands, `${page.match.id} ${player.id}`);
      assert.equal(html.match(/data-form-dot="(net_error|out_long|out_wide|out_both)"/g)?.length ?? 0, missDots);
      assert.equal(html.match(/data-form-reading/g)?.length ?? 0, form.rows.filter((row) => row.reading !== null).length);
      bands += rowBands;
      dots += missDots;
      // No percentages, timing or coverage numbers, joint names or third feature; the 3D waits to be opened.
      const text = visibleText(html);
      assert.doesNotMatch(text, /%|COCO|関節|被覆|ばらつき|タイミング/);
      assert.doesNotMatch(html, /data-testid="(viz-frame|form-compare)"/);
      assert.match(html, /data-testid="form-compare-toggle"/);
    }
  }
  assert.ok(bands > 0 && dots > 0);
});

test("フォームの違い says in one line when the match has no poses, and a counts-only stroke draws no scale", () => {
  const page = pages[0];
  const player = page.players[0];
  const none: AnalysisPage = { ...page, form: { available: false }, byPlayer: Object.fromEntries(Object.entries(page.byPlayer).map(([id, a]) => [id, { ...a, form: null }])) };
  const html = renderToStaticMarkup(<FormSection page={none} player={player} open={() => {}} />);
  assert.equal(visibleText(html).match(/打点の姿勢の記録がありません/g)?.length, 1);
  assert.doesNotMatch(html, /data-form-row/);

  const form = page.byPlayer[player.id].form!;
  const countsOnly = { ...form.rows[0], features: { trunkLean: null, kneeFlexion: null }, reading: null };
  const small: AnalysisPage = { ...page, byPlayer: { ...page.byPlayer, [player.id]: { ...page.byPlayer[player.id], form: { ...form, rows: [countsOnly] } } } };
  const row = renderToStaticMarkup(<FormSection page={small} player={player} open={() => {}} />);
  assert.match(visibleText(row), new RegExp(`成功${countsOnly.successCount}本・ミス${countsOnly.missCount}本`));
  assert.doesNotMatch(row, /data-form-feature|data-form-band|data-form-dot/);
});

test("「データについて」 counts the shots フォームの違い leaves out, without their reasons", () => {
  let counted = 0;
  for (const page of pages) {
    for (const player of page.players) {
      const { resultUnknown, missing } = page.byPlayer[player.id].form!.excluded;
      const text = visibleText(renderToStaticMarkup(<DataNotes page={page} player={player} />));
      assert.equal(text.includes(`結果がわからない打球 ${resultUnknown}本（フォームの違いに含めない）`), resultUnknown > 0);
      assert.equal(text.includes("姿勢を測れなかった打球"), missing.trunkLean + missing.kneeFlexion > 0);
      if (missing.kneeFlexion > 0) assert.ok(text.includes(`膝の曲がり${missing.kneeFlexion}本`));
      assert.doesNotMatch(text, /weak_views|timing_|window_|contact_input/);
      counted += resultUnknown;
    }
  }
  assert.ok(counted > 0);
});

test("「データについて」 counts the points whose ending is unknown, with the ones the pair lost", () => {
  const page = pages[0];
  const player = page.players[0];
  const notes = (unattributed: { all: number; lost: number | null }) => {
    const analysis = { ...page.byPlayer[player.id], losses: { ...page.byPlayer[player.id].losses, unattributed } };
    return visibleText(renderToStaticMarkup(<DataNotes page={{ ...page, byPlayer: { ...page.byPlayer, [player.id]: analysis } }} player={player} />));
  };
  // Meiji V6 for pair A: 12 of 69 points, 6 of them lost (#4838).
  assert.ok(notes({ all: 12, lost: 6 }).includes("終わり方がわからないポイント 12点・うち失点6点（重要ポイント・どう失点したかに含めない）"));
  assert.ok(notes({ all: 3, lost: 0 }).includes("終わり方がわからないポイント 3点（重要ポイントに含めない）"));
  assert.doesNotMatch(notes({ all: 0, lost: 0 }), /終わり方/);
  // The page's own counts are the points' (the demo has unknown endings too).
  let seen = 0;
  for (const p of pages) for (const card of p.players) {
    const { all, lost } = p.byPlayer[card.id].losses.unattributed;
    const match = matches.find(({ id }) => id === p.match.id)!;
    const unknown = match.points.filter((point) => {
      const finish = pointFinish(point);
      return finish === null || (finish.kind === "error" && finish.by === null);
    });
    assert.equal(all, unknown.length);
    assert.equal(lost, unknown.filter((point) => point.winner !== null && point.winner.side !== card.side).length);
    seen += all;
  }
  assert.ok(seen > 0);
});
