// What one key press saves for a clip. node --test <this file>
import {test} from 'node:test';
import assert from 'node:assert/strict';
import {opening, scoreOf, whyUnknown} from '../../../../src/tennis_scene/human_annotation/web/static/scoring.js';

const incoming = {games: [1, 0], points: [2, 1], points_label: '2–1', server: 'B'};
const view = more => ({chain_available: false, chain_broken: false, incoming: null, before_points: null, ...more});
function match(clips, views, type = 'soft_tennis') {
  return {match: {rules: {type}, first_server: 'A'}, clips: clips.map((score, index) => ({name: `c${index}`, start_sec: index, end_sec: index + 0.5, score})),
    score_views: Object.fromEntries(views.map((value, index) => [`c${index}`, view(value)]))};
}

test('the first rally starts at zero with the first server', () => {
  const soft = match([null], [{}]);
  assert.deepEqual(opening(soft, soft.clips[0]), {source: 'anchor', count: {games: [0, 0], points: [0, 0]}, points: '0–0', server: 'A'});
  assert.deepEqual(scoreOf(soft, soft.clips[0], {status: 'confirmed', winner: 'A'}),
    {status: 'confirmed', winner: 'A', note: '', server: null, server_source: 'auto', before_source: 'anchor', before: {games: [0, 0], points: [0, 0]}});
  const hard = match([null], [{}], 'tennis');
  assert.deepEqual(scoreOf(hard, hard.clips[0], {status: 'confirmed', winner: 'B'}).before, {games: [0, 0], points: [0, 0], sets: [0, 0]});
});

test('practice before the match does not hide the start of the count', () => {
  const project = match([{status: 'not_point', note: '練習'}, null, null], [{}, {}, {}]);
  assert.equal(opening(project, project.clips[1]).source, 'anchor');
  assert.equal(opening(project, project.clips[2]), null, 'an undecided rally comes before it');
});

test('a rally continues the count of the one before without copying it', () => {
  const project = match([{status: 'confirmed'}, null], [{}, {chain_available: true, incoming}]);
  assert.deepEqual(opening(project, project.clips[1]), {source: 'chain', count: incoming, points: '2–1', server: 'B'});
  const score = scoreOf(project, project.clips[1], {status: 'confirmed', winner: 'B'});
  assert.deepEqual([score.before_source, score.before], ['chain', null]);
});

test('without a known count nothing is guessed', () => {
  const project = match([null, null], [{}, {}]);
  assert.throws(() => scoreOf(project, project.clips[1], {status: 'confirmed', winner: 'A'}), /前の c0 がまだ決まっていません/);
  const broken = match([null, {status: 'confirmed', winner: 'A', note: '', before: {games: [0, 0], points: [1, 1]}, before_source: 'chain'}], [{}, {chain_broken: true}]);
  assert.equal(opening(broken, broken.clips[1]), null, 'the saved count of a broken chain is not trusted');
});

test('the reason for an unknown count names what to do next', () => {
  const won = {status: 'confirmed', winner: 'A'}, skipped = {status: 'not_point', note: '挨拶'};
  const reason = (scores, after) => { const project = match([...scores, null], [...scores.map(() => ({after})), {}]); return whyUnknown(project, project.clips.at(-1)); };
  assert.equal(reason([won, null, {status: 'auto'}, skipped]).gap.name, 'c2', 'the nearest undecided clip comes first');
  const ended = {games: [4, 1], points: [0, 0], points_label: '試合終了'};
  assert.match(reason([won, skipped], ended).text, /前の c0 で試合が終わっています/);
  const unclear = reason([won, {status: 'unknown', note: '最後が映っていない'}], null);
  assert.deepEqual([unclear.gap, /「カウントを直す」/.test(unclear.text)], [null, true]);
});

test('a correction keeps what was typed for the clip', () => {
  const typed = {status: 'confirmed', winner: 'A', note: 'ネット際', server: 'B', server_source: 'manual',
    before: {games: [2, 2], points: [0, 1]}, before_source: 'anchor'};
  const project = match([null, typed], [{}, {before_points: '0–1'}]);
  assert.deepEqual(scoreOf(project, project.clips[1], {status: 'confirmed', winner: 'B'}), {...typed, winner: 'B'});
});

test('a reason belongs to its own decision', () => {
  const project = match([{status: 'confirmed'}, {status: 'unknown', winner: null, note: '判定が見えない', server: 'A', server_source: 'auto', before: incoming, before_source: 'chain'}],
    [{}, {chain_available: true, incoming, before_points: '2–1'}]);
  assert.equal(scoreOf(project, project.clips[1], {status: 'confirmed', winner: 'A'}).note, '');
  const skipped = scoreOf(project, project.clips[1], {status: 'not_point', note: 'レット・やり直し'});
  assert.ok(!('before' in skipped), 'a clip that is not a point has no count of its own');
  assert.equal(skipped.note, 'レット・やり直し');
});
