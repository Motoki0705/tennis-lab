// Looking through a saved match without being able to change it. Run by test_browser.py.
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import {open} from './page_tools.mjs';

const {browser, go, noticed, page, press, problems, project, row, showing, shows, text, writes} = await open({match: 'match_901', readOnly: true});
try {
  const before = await project();
  assert.equal(await text('#saved'), '見るだけの画面');
  for (const key of ['1', '2', '3', '4']) {
    await press(`Shift+Digit${key}`); if (key === '2') await row('clip_000').click();
    assert.equal(await page.locator('.edit-only:visible').count(), 0, `step ${key} offers an edit`);
    await press('i', 'o', 'c', 'Delete', 'a', 'b', 'x', 'Shift+I', 'Shift+O', 'Shift+Period', 'Control+z');
  }
  await noticed(/見るだけの画面なので、変更できません/);
  await press('n'); await noticed(/見るだけの画面では音を読み取らない/);

  // cam1 was started one second later: no picture before that, then frames of its own clock.
  await press('Shift+Digit2', 'Digit0'); await go('0:00');
  const [first, second] = await showing(0);
  assert.deepEqual([first.outside, second.outside], [false, true]);
  assert.match(await text('.view[data-camera=cam1] .missing'), /この時刻の映像はありません/);
  await go('0:02'); assert.deepEqual((await showing(2)).map(({frame}) => frame), [120, 60]);
  await row('clip_001').click(); await showing(5);

  await press('Shift+Digit3'); await row('clip_000').click();
  assert.match(await text('#score-after'), /ポイント 3–1/);
  assert.match(await text('#scoreboard'), /青ペア.*赤ペア/);
  await row('clip_001').click();
  assert.match(await row('clip_001').textContent(), /カウントの飛び/);
  assert.match(await text('#score-warning-text'), /前のクリップの終わりと違います/);
  await page.click('#score-csv summary');
  const [download] = await Promise.all([page.waitForEvent('download'), page.click('#score-csv-download')]);
  assert.match(await readFile(await download.path(), 'utf8'), /clip_000,confirmed,,,0,0,2,1,A,A,/);

  await press('Shift+Digit4'); await row('clip_000').click();
  await shows('#clips .active .detail', /^まだ$/);
  assert.match(await text('#export-detail'), /まだ動画を作っていません/);

  assert.deepEqual(writes, [], 'a review sends nothing that could write');
  assert.deepEqual(await project(), before);
  assert.deepEqual(problems, []);
} finally { await browser.close(); }
