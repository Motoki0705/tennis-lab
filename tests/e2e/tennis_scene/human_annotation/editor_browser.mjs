// One annotator, from an untouched match to finished videos. Run by test_browser.py.
import assert from 'node:assert/strict';
import {once} from 'node:events';
import {readFile} from 'node:fs/promises';
import {facts, open} from './page_tools.mjs';

const near = (value, expected, tolerance, what = '') => assert.ok(Math.abs(value - expected) <= tolerance, `${what} ${value} is not ${expected} ± ${tolerance}`);
const {answer, base, browser, go, noticed, page, pictures, press, problems, project, ready, row, selected, showing, shows, streamed, text, until} =
  await open({match: 'match_900', readOnly: false});
const step = name => console.error(`${new Date().toISOString().slice(11, 19)} ${name}`);
try {
  let state = await project();
  assert.deepEqual([state.clips, state.match, state.revision], [[], null, 0], 'use a match nobody has annotated');
  const {fps} = state.sources[0], cameras = state.sources.map(source => source.camera_id);

  step('an untouched match opens on synchronization, with every camera on its exact frame');
  assert.equal(await page.getAttribute('body', 'data-step'), 'sync');
  assert.match(await page.locator('#startup-notice:visible').textContent(), /creation_time/);
  assert.deepEqual((await showing(0)).map(({camera}) => camera), cameras);
  for (const [key, frame] of [['Period', 1], ['Period', 2], ['Period', 3], ['Comma', 2]]) { await press(key); await showing(frame / fps, {atOnce: true}); }
  await showing(2 / fps);
  await go('0:12.5'); await showing(12.5);
  await press('ArrowRight'); await showing(13.5);

  step('sound aligns the cameras; nothing is saved before the person agrees');
  await page.waitForFunction(() => document.getElementById('sound-state').textContent === '');
  await page.click('#audio-sync'); await page.waitForSelector('#proposal:not([hidden])');
  assert.deepEqual(await page.locator('#proposal-rows td:last-child').allTextContents(), ['基準', 'はっきり一致', 'はっきり一致']);
  assert.equal((await project()).revision, 0);
  await page.click('#apply-proposal');
  state = await until(({revision}) => revision === 1);
  state.sources.forEach((source, index) => near(source.offset_sec, facts.offsets[index], 0.02, source.camera_id));
  assert.equal(await page.isVisible('#startup-notice'), false, 'the first offsets are no longer in use');
  await go('0:10'); const together = (await showing(10)).map(({moment}) => moment);
  assert.ok(Math.max(...together) - Math.min(...together) <= 3, `cameras show moments ${together}`);

  step('after a skip all cameras play on together');
  await press('Space'); await shows('#play', /停止/); await press('ArrowRight');
  const played = []; // moments on screen, in hundredths of a second, as long as they are the same for all cameras
  for (const last = Date.now() + 30000; played.length < 6;) {
    const moments = (await pictures()).map(({moment}) => moment);
    if (Math.max(...moments) - Math.min(...moments) <= 10) played.push(moments[0]); else played.length = 0;
    assert.ok(Date.now() < last, `the cameras show moments ${moments}`); await page.waitForTimeout(100);
  }
  assert.ok(played.at(-1) - played[0] >= 30, `the match does not play: ${played}`);
  await press('Space'); await go('0:10'); await showing(10);

  step('N stops where the ball is hit');
  await press('n');
  await page.waitForFunction(start => document.getElementById('time').value !== start, '0:10.00');
  await page.waitForFunction(() => [...document.querySelectorAll('.view')].every((view, index) => // the pictures of the time shown in the table
    document.querySelectorAll('#camera-rows output')[index].textContent.endsWith(` · ${view.dataset.frame}`)));
  for (const {moment} of await pictures()) near(moment / 100, facts.hits.find(hit => hit > facts.zero + 10), 0.05, 'hit');

  step('one camera can be moved by frames; several presses are one change');
  await press('Digit2', 'Shift+Period', 'Shift+Period');
  const [, second] = state.sources;
  state = await until(({revision}) => revision > 1);
  assert.equal(state.revision, 2); near(state.sources[1].offset_sec, second.offset_sec + 2 / fps, 1e-9);
  await press('Digit1', 'Shift+Period'); await noticed(/基準なので動かしません/);
  await press('Control+z');
  state = await until(({revision}) => revision > 2);
  assert.deepEqual(state.sources.map(source => source.offset_sec)[1], second.offset_sec);

  step('a rally is cut while the match plays on');
  await press('Shift+Digit2');
  assert.deepEqual([await page.locator('.view:visible').count(), await streamed()], [1, ['cam0']]);
  await go('0:01.5'); await showing(1.5);
  await press('i', 'Space');
  await page.waitForFunction(() => Number(document.getElementById('time').value.split(':')[1]) > 3);
  await press('o');
  state = await until(({clips}) => clips.length === 1);
  await shows('#clip-title', /^clip_000/); assert.match(await text('#play'), /停止/, 'cutting does not stop the match');
  await press('Space');
  assert.equal(state.clips[0].start_sec, 1.5); assert.ok(state.clips[0].end_sec > 3 && state.clips[0].end_sec < 12);

  step('its edges are corrected by frames, by typing, at the playhead and by dragging');
  const plus = page.locator('[data-trim=start][data-frames="1"]');
  await plus.click(); await plus.click();
  const start = 1.5 + 2 / fps;
  state = await until(({clips: [clip]}) => Math.abs(clip.start_sec - start) < 1e-9);
  await showing(start);
  await page.fill('#clip-end', '０：０６．５'); await press('Enter');
  await until(({clips: [clip]}) => clip.end_sec === 6.5);
  await go('0:06.25'); await press('Shift+O');
  await until(({clips: [clip]}) => clip.end_sec === 6.25);
  const handle = await page.locator('.clip-bar.active .edge.end').boundingBox();
  await page.mouse.move(handle.x + handle.width / 2, handle.y + handle.height / 2); await page.mouse.down();
  await page.mouse.move(handle.x + 40, handle.y + 5, {steps: 4}); await page.mouse.up();
  state = await until(({clips: [clip]}) => clip.end_sec > 6.3);
  await showing(state.clips[0].end_sec - 1 / fps);
  await page.fill('#clip-name', 'first_rally'); await press('Enter');
  await until(({clips: [clip]}) => clip.name === 'first_rally'); await row('first_rally').waitFor();

  step('settings that were clicked do not swallow the keys');
  await page.click('#segment-options summary'); await page.click('#auto-add');
  await press('Space'); await shows('#play', /停止/); await press('Space'); assert.equal(await page.isChecked('#auto-add'), false);
  await go('0:09.8'); await press('i'); await go('0:13.2'); await press('o');
  assert.equal((await project()).clips.length, 1, 'without the setting O only marks the end');
  await press('c'); await until(({clips}) => clips.length === 2);
  await page.click('#auto-add'); await page.click('#segment-options summary');
  // A Japanese input method hides the letter, but not the key.
  await go('0:19.5'); await page.evaluate(() => document.body.dispatchEvent(new KeyboardEvent('keydown', {key: 'Process', code: 'KeyI', bubbles: true})));
  await go('0:23'); await press('o'); await until(({clips}) => clips.length === 3);
  await go('0:30'); await press('i'); await go('0:31.9'); await press('o');
  state = await until(({clips}) => clips.length === 4);
  const [first, next, third, last] = state.clips.map(clip => clip.name);
  assert.deepEqual(state.clips.slice(1).map(clip => [clip.start_sec, clip.end_sec]), [[9.8, 13.2], [19.5, 23], [30, 31.9]]);
  await row(third).click(); await press('Delete'); await until(({clips}) => clips.length === 3);
  await page.locator('.notice button', {hasText: '取り消す'}).click();
  await until(({clips}) => clips.some(clip => clip.name === third)); await selected(third);

  step('a clip that a camera does not cover is pointed out');
  await go('0:32'); await press('i'); await go('0:34'); await press('o');
  await noticed(/cam1 に映っていない時間があります/);
  await press('Control+z'); await until(({clips}) => clips.length === 4);

  step('one key per rally records the count and shows the next rally');
  await press('Shift+Digit3');
  await page.fill('#match-a', '青ペア'); await page.fill('#match-b', '赤ペア'); await press('Enter');
  await until(({match}) => match !== null); await row(first).click();
  await press('a'); await selected(next); await shows('#play', /停止/);
  await press('b'); await selected(third);
  await press('x'); await page.waitForSelector('#reason-form:not([hidden])'); await press('Enter'); await selected(last);
  await press('a');
  state = await until(({clips}) => clips.every(clip => clip.score && clip.score.status !== 'auto'));
  assert.deepEqual(state.clips.map(clip => [clip.score.status, clip.score.winner, clip.score.before?.points ?? null]),
    [['confirmed', 'A', [0, 0]], ['confirmed', 'B', [1, 0]], ['not_point', null, null], ['confirmed', 'A', [1, 1]]]);
  await noticed(/これで全部です/);
  await shows('#score-after', /ポイント 2–1/);

  step('a correction names the counts it changes and waits for agreement');
  await row(first).click(); const {revision} = await project();
  await press('b'); await answer(false, `${next}、${last}`);
  assert.equal((await project()).revision, revision);
  await press('b'); await answer(true, `${next}、${last}`);
  state = await until(project => project.revision > revision);
  assert.deepEqual(state.clips.map(clip => clip.score.before?.points ?? null), [[0, 0], [0, 1], null, [0, 2]]);

  step('a gap in the count leads back to where it began');
  await page.click('#score-fix summary'); await page.click('#score-clear'); await answer(true, 'つながりが切れます', next);
  await until(({clips: [clip]}) => clip.score === null);
  await row(next).click(); await shows('#clips .active', /つながり切れ/);
  await page.click('#score-to-gap'); await selected(first);
  await press('b');
  state = await until(({clips, score_views: views}) => clips[0].score && !views[next].chain_broken);
  assert.deepEqual(state.clips[3].score.before.points, [0, 2]);

  step('the counts travel through CSV');
  await page.click('#score-csv summary');
  const [download] = await Promise.all([page.waitForEvent('download'), page.click('#score-csv-download')]);
  const csv = await readFile(await download.path(), 'utf8');
  assert.match(csv, new RegExp(`${next},confirmed,,,0,0,0,1,A,B,`));
  await page.setInputFiles('#score-csv-file', {name: 'edited.csv', mimeType: 'text/csv', buffer: Buffer.from(`${csv.split('\r\n')[0]}\r\n${last},confirmed,,,0,0,3,3,A,B,映像で確認\r\n`)});
  await page.click('#score-csv-form button');
  await until(({clips}) => clips[3].score.note === '映像で確認');
  await press('Control+z'); await until(({clips}) => clips[3].score.note === '');

  step('a change made elsewhere is shown, not overwritten');
  state = await project();
  await page.request.post(`${base}/api/edit`, {data: {action: 'update', revision: state.revision, name: last, start_sec: 30, end_sec: 32}});
  await press('Shift+Digit2'); await row(last).click();
  await page.locator('[data-trim=end][data-frames="-1"]').click(); await noticed(/ほかの画面で変更されていた/);
  assert.equal((await project()).clips[3].end_sec, 32);
  await page.waitForFunction(() => document.getElementById('clip-end').value === '0:32.000');
  await page.locator('[data-trim=end][data-frames="-10"]').click(); await until(({clips}) => Math.abs(clips[3].end_sec - (32 - 10 / fps)) < 1e-9);

  step('videos are made, not at all when stopped, and again after a change');
  await press('Shift+Digit4'); await row(last).click();
  const exported = name => page.waitForFunction(clip => document.querySelector(`#clips [data-clip="${clip}"] .detail`).textContent === '書き出し済み', name, {timeout: 90000});
  await page.waitForFunction(() => !document.getElementById('export-one').disabled);
  await page.click('#export-pending'); await page.click('#cancel-job'); await noticed(/書き出しを止めました。0件は完成しています/);
  await shows('#export-pending', /まだの 4 件を書き出す/);
  await page.click('#export-one'); await exported(last);
  await press('Shift+Digit2'); await page.fill('#clip-start', '30.5'); await press('Enter'); await until(({clips}) => clips[3].start_sec === 30.5);
  await press('Shift+Digit4');
  await page.waitForFunction(clip => document.querySelector(`#clips [data-clip="${clip}"] .detail`).textContent === '内容が変わった', last);
  await page.click('#export-replace'); await answer(true, last); await exported(last);

  step('restarting the server brings the page back to the same place');
  await press('Shift+Digit2', 'Digit3'); await go('0:20.25'); await press('i'); await showing(20.25);
  await page.waitForTimeout(1000); // the place is remembered with a short delay
  process.stdout.write('stop\n'); await once(process.stdin, 'data');
  await press('Digit1', 'Shift+Digit4', 'Shift+Digit2', 'Digit3'); await page.waitForSelector('#banner:not([hidden])');
  let compared; const disk = new Promise(done => { compared = done; }); // a busy disk takes long to compare the videos
  await page.route('**/api/review?*', async route => { await disk; await route.continue(); });
  process.stdout.write('start\n'); await once(process.stdin, 'data');
  await page.waitForFunction(() => performance.getEntriesByType('navigation')[0].type === 'reload'); await ready();
  assert.equal(await text('#steps [data-step=export] small'), '確認中', 'not that no video has been made');
  assert.equal(await text('#export-pending'), '書き出し済みか確認しています', 'nor that all of them have been made');
  compared(); await shows('#steps [data-step=export] small', /^1\/4$/);
  assert.deepEqual([await page.inputValue('#time'), await text('#in-time'), await page.getAttribute('body', 'data-step'), await streamed()],
    ['0:20.25', '0:20.25', 'segment', ['cam2']]);
  await showing(20.25); assert.equal((await project()).clips.length, 4);

  step('what gets lost on the way is sent again, and a change is made only once');
  // Between Windows and WSL a connection may stay open although nothing will ever come back.
  const lose = path => page.route(`**/${path}`, () => {}, {times: 1});
  await lose('api/media/0'); await press('Digit1'); await showing(20.25);
  await lose('api/frame/0/*'); await go('0:21'); await showing(21); await press('Period', 'Period'); await showing(21 + 2 / fps, {atOnce: true});
  const {revision: counted} = await project();
  await lose('api/edit'); await row(last).click(); await page.locator('[data-trim=end][data-frames="1"]').click();
  await until(({revision: now, clips}) => now === counted + 1 && Math.abs(clips[3].end_sec - (32 - 9 / fps)) < 1e-9);
  await page.route(`${base}/`, async route => { // the same, sooner
    const response = await route.fetch(), body = await response.text(); assert.match(body, /reload\(\), 10000\)/);
    await route.fulfill({response, body: body.replace('10000', '1500')});
  }, {times: 1});
  await lose('static/core.js'); await page.reload({waitUntil: 'commit'});
  await page.waitForFunction(() => document.body?.dataset.step === 'segment' && !document.getElementById('starting'));
  await showing(32 - 10 / fps); assert.equal((await project()).revision, counted + 1);
  await press('Control+z'); await until(({revision: now, clips}) => now === counted + 2 && Math.abs(clips[3].end_sec - (32 - 10 / fps)) < 1e-9);

  step('every step fits common screens without scrolling the page');
  for (const [width, height, picture] of [[1280, 720, 780], [1366, 768, 900], [1920, 950, 1200]]) {
    await page.setViewportSize({width, height});
    for (const [key, name] of [['1', 'sync'], ['2', 'segment'], ['3', 'score'], ['4', 'export']]) {
      await press(`Shift+Digit${key}`); await page.waitForTimeout(150);
      const [below, beside, wide] = await page.evaluate(() => [document.documentElement.scrollHeight - innerHeight, document.documentElement.scrollWidth - innerWidth,
        document.querySelector('.view.selected .picture').clientWidth]);
      assert.deepEqual([below, beside], [0, 0], `${name} at ${width}×${height} scrolls`);
      if (name !== 'sync') assert.ok(wide >= picture, `${name} at ${width}×${height} shows a picture only ${wide} px wide`);
    }
  }

  step('what the person last saw of the exported clip');
  await press('Shift+Digit2', 'Digit0'); await row(last).click();
  const [clip] = (await project()).clips.slice(-1), frames = seen => Object.fromEntries(seen.map(({camera, frame}) => [camera, frame]));
  const opening = frames(await showing(clip.start_sec));
  await page.click('#clip-end-here').catch(() => {}); // never past the start: refused, and nothing changes
  assert.equal((await project()).clips.at(-1).end_sec, clip.end_sec);
  assert.deepEqual(problems, []);
  process.stdout.write(`${JSON.stringify({clip, opening})}\n`);
} finally { await browser.close(); process.stdin.destroy(); }
