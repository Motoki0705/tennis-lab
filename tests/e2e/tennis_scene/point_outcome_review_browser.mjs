// Browser regression test for the point outcome review page.
// It starts its own disposable fixture server (point_outcome_review_server.py) and
// saves only into that temporary match.
//   PLAYWRIGHT_MODULE=/absolute/node_modules/playwright/index.mjs node tests/e2e/tennis_scene/point_outcome_review_browser.mjs
import assert from 'node:assert/strict';
import {execFileSync, spawn} from 'node:child_process';
import path from 'node:path';
import {fileURLToPath, pathToFileURL} from 'node:url';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../../..');
const PYTHON = process.env.PYTHON ?? path.join(ROOT, '.venv/bin/python');
// The page before the redesign. A correction must post exactly what it posted.
const OLD_PAGE_REVISION = '72c44002a';
const OLD_PAGE = execFileSync('git', ['show', `${OLD_PAGE_REVISION}:src/tennis_scene/point_outcome_review/point_outcome.html`], {cwd:ROOT, encoding:'utf8'});
const FIXTURE_CLIPS = ['clip_009', 'clip_012', 'clip_030'];
const {chromium} = await import(pathToFileURL(process.env.PLAYWRIGHT_MODULE).href);

const server = spawn(PYTHON, ['tests/e2e/tennis_scene/point_outcome_review_server.py', '--port', '0'], {
  cwd:ROOT, env:{...process.env, PYTHONPATH:ROOT}, stdio:['ignore', 'pipe', 'pipe'],
});
let stdout = '';
let stderr = '';
server.stdout.on('data', chunk => { stdout += chunk; });
server.stderr.on('data', chunk => { stderr += chunk; });
const exited = new Promise(resolve => server.on('exit', code => resolve(code)));
const base = await new Promise((resolve, reject) => {
  const timer = setTimeout(() => reject(new Error(`The fixture server did not start:\n${stderr}`)), 90_000);
  server.stderr.on('data', () => {
    const found = stderr.match(/http:\/\/localhost:\d+\//);
    if (found) { clearTimeout(timer); resolve(found[0]); }
  });
  exited.then(code => reject(new Error(`The fixture server exited with ${code}:\n${stderr}`)));
});

const browser = await chromium.launch({headless:true, ...(process.env.CHROMIUM_PATH ? {executablePath:process.env.CHROMIUM_PATH} : {})});
const page = await browser.newPage({viewport:{width:1440, height:900}});
page.setDefaultTimeout(10_000);
const errors = [];
page.on('pageerror', error => errors.push(error.message));

const title = () => page.locator('#clip-title small').textContent();
const stateOf = name => page.locator(`#progress button[data-clip="${name}"]`).getAttribute('data-state');
const seconds = async () => Number.parseFloat(await page.locator('#clock').textContent());
const pressed = selector => page.locator(selector).getAttribute('aria-pressed');
async function waitForVideo() {
  await page.waitForFunction(() => document.querySelector('#loading').hidden && !document.querySelector('#source').paused);
  await page.waitForFunction(() => {
    const pixel = document.querySelector('#main-view').getContext('2d').getImageData(640, 200, 1, 1).data;
    return pixel[0] + pixel[1] + pixel[2] > 0;
  });
}
async function openClip(name) {
  await page.locator(`#progress button[data-clip="${name}"]`).click();
  await page.waitForFunction(clip => document.querySelector('#clip-title small').textContent === clip, name);
}
async function capturePost(action) {
  let body = null;
  await page.route('**/review', async route => {
    body = route.request().postDataJSON();
    await route.fulfill({status:400, contentType:'application/json', body:JSON.stringify({detail:'captured by the browser test'})});
  });
  await action();
  await page.waitForFunction(() => document.querySelector('#notice').className === 'error' || document.querySelector('#notice').textContent.includes('保存できません'));
  await page.unroute('**/review');
  assert.ok(body, 'The page did not post the review');
  return body;
}

// Inputs for one correction, applied the same way on the new and the old page.
const SCENARIOS = [
  {clip:'clip_009', cause:'out_wide', confidence:'medium', note:'サイドラインの外'},
  {clip:'clip_009', contact:'e004', note:'サーブが決め手'},
  {clip:'clip_009', cause:'unknown', reason:'隠れて見えない', contact:null, terminal:null, note:'見えない'},
  {clip:'clip_009', contact:'e004', team:'B', terminal:'e005', note:'向きを直した'},
  {clip:'clip_012', unreturned:'serve_ace', note:'サーブに触れず'},
  {clip:'clip_012', cause:'other', other:'failed_to_clear_no_net', contact:'e090', team:'B', terminal:'e091', note:'自分の側に落ちた'},
  {clip:'clip_030', cause:'other', other:'body_hit', note:'体に当たった'},
];

async function applyNew(scenario) {
  const click = (group, value) => page.locator(`#${group} button[data-value="${value ?? ''}"]`).click();
  if (scenario.cause) await click('cause-choices', scenario.cause);
  if (scenario.unreturned) await click('unreturned-choices', scenario.unreturned);
  if (scenario.other) {
    const known = await page.locator(`#other-choices button[data-value="${scenario.other}"]`).count();
    if (known) await click('other-choices', scenario.other); else await page.fill('#other-code', scenario.other);
  }
  if (scenario.reason) await page.fill('#reason-text', scenario.reason);
  if ('contact' in scenario) await click('contact-choices', scenario.contact);
  if ('team' in scenario) await click('side-choices', scenario.team);
  if ('terminal' in scenario) await click('terminal-choices', scenario.terminal);
  if (scenario.confidence) await click('confidence-choices', scenario.confidence);
  await page.fill('#note', scenario.note);
}

function oldSide(row, scenario) {
  if ('team' in scenario) return scenario.team === null ? null : row.side_by_team[scenario.team];
  if (!('contact' in scenario) || scenario.contact === row.point.deciding_contact_event_id) return row.point.deciding_contact_side;
  return row.contacts.find(contact => contact.id === scenario.contact)?.side ?? null;
}

async function oldEntry(raw, data, scenario) {
  const row = data.rows.find(item => item.name === scenario.clip);
  await page.route(`${base}previous-page`, route => route.fulfill({contentType:'text/html', body:OLD_PAGE.replace('__POINT_REVIEW__', raw)}));
  await page.goto(`${base}previous-page`);
  await page.selectOption('#clip', scenario.clip);
  if (scenario.cause) await page.selectOption('select[name=cause]', scenario.cause);
  const detail = scenario.unreturned ?? scenario.other ?? scenario.reason;
  if (detail !== undefined) await page.fill('input[name=detail]', detail);
  if ('contact' in scenario) await page.selectOption('select[name=contact]', scenario.contact ?? '');
  const side = oldSide(row, scenario);
  await page.selectOption('select[name=side]', side === null ? '' : String(side));
  if ('terminal' in scenario) await page.selectOption('select[name=terminal]', scenario.terminal ?? '');
  if (scenario.confidence) await page.selectOption('select[name=confidence]', scenario.confidence);
  await page.fill('textarea[name=rationale]', scenario.note);
  await page.click('button[type=submit]');
  let body = null;
  await page.route('**/review', async route => {
    body = route.request().postDataJSON();
    await route.fulfill({status:400, contentType:'application/json', body:JSON.stringify({detail:'captured'})});
  });
  await page.click('#save');
  await page.waitForFunction(() => document.querySelector('#message').textContent.includes('保存できませんでした'));
  await page.unroute('**/review');
  await page.unroute(`${base}previous-page`);
  return body.points.find(point => point.clip_name === scenario.clip);
}

async function newEntry(scenario) {
  await page.evaluate(() => localStorage.clear());
  await page.goto(base);
  for (const name of FIXTURE_CLIPS) {
    await openClip(name);
    if (name !== scenario.clip) {
      await page.keyboard.press('Enter');
      continue;
    }
    await page.keyboard.press('x');
    await applyNew(scenario);
    assert.equal(await page.locator('#correction-problem').textContent(), '', `${JSON.stringify(scenario)} is a valid correction`);
    await page.keyboard.press('Control+Enter');
    assert.equal(await stateOf(name), 'corrected');
  }
  const round = await capturePost(() => page.locator('#save').click());
  assert.deepEqual(round.points.map(point => point.clip_name), FIXTURE_CLIPS);
  return round.points.find(point => point.clip_name === scenario.clip);
}

let posted = null;
try {
  await page.goto(base);
  const raw = await page.locator('#review-data').textContent();
  const data = JSON.parse(raw);
  assert.deepEqual(data.rows.map(row => row.name), FIXTURE_CLIPS, 'Only the disposable fixture match may be saved');

  // The card speaks in pairs and Japanese, never in axes or codes.
  await waitForVideo();
  assert.equal(await title(), 'clip_009');
  assert.equal(await page.locator('#ai-cause').textContent(), 'ネットミス');
  assert.equal(await page.locator('#ai-flow').textContent(), 'Bペアの打球→Aペアの得点');
  assert.match(await page.locator('#ai-score').textContent(), /得点の記録: Aペア · 映像で見た得点側: Aペア/);
  assert.doesNotMatch(await page.locator('aside').innerText(), /[+-]1Y|±|e0\d\d|net_fault|groundstroke|元フレーム/);
  assert.equal(await page.evaluate(() => document.querySelector('#source').playbackRate), 0.5);
  assert.equal(await pressed('#loop-focus'), 'true');
  assert.equal(await page.locator('#remaining').textContent(), '残り 3件');
  assert.equal(await page.locator('#save').isDisabled(), true);

  // Keyboard: pause, step one frame each way, jump between contacts, change speed.
  const waitClock = value => page.waitForFunction(
    target => Math.abs(Number.parseFloat(document.querySelector('#clock').textContent) - target) < 0.011, value,
  );
  await page.keyboard.press(' ');
  await page.waitForFunction(() => document.querySelector('#source').paused);
  await page.locator('#track .marker[data-contact="e004"]').click();
  await waitClock(15 / 30);
  await page.keyboard.press('ArrowRight');
  await waitClock(16 / 30);
  await page.keyboard.press('ArrowLeft');
  await page.keyboard.press('ArrowLeft');
  await waitClock(14 / 30);
  await page.keyboard.press(']');
  await waitClock(15 / 30);
  await page.keyboard.press(']');
  await waitClock(18 / 30);
  await page.keyboard.press('[');
  await waitClock(15 / 30);
  await page.keyboard.press(' ');
  await page.waitForFunction(() => !document.querySelector('#source').paused);
  await page.keyboard.press('3');
  assert.equal(await page.evaluate(() => document.querySelector('#source').playbackRate), 1);
  await page.keyboard.press('2');
  await page.keyboard.press('l');
  assert.equal(await pressed('#loop-all'), 'true');
  await page.keyboard.press('l');
  assert.equal(await pressed('#loop-focus'), 'true');

  // Enter confirms and opens the next clip that is not reviewed.
  await page.keyboard.press('Enter');
  await page.waitForFunction(() => document.querySelector('#clip-title small').textContent === 'clip_012');
  assert.equal(await stateOf('clip_009'), 'confirmed');
  assert.equal(await page.locator('#remaining').textContent(), '残り 2件');

  // Touching a field blocks the confirmation until the edit is reverted.
  await page.keyboard.press('x');
  assert.equal(await page.locator('#correction').isVisible(), true);
  assert.equal(await page.locator('#agree').isDisabled(), false, 'an untouched correction panel still allows a confirmation');
  await page.locator('#cause-choices button[data-value="out_long"]').click();
  assert.equal(await page.locator('#agree').isDisabled(), true);
  await page.locator('#ai-cause').click();
  await page.keyboard.press('Enter');
  assert.equal(await title(), 'clip_012');
  assert.equal(await stateOf('clip_012'), 'todo');
  assert.match(await page.locator('#verdict-note').textContent(), /訂正中/);
  await page.locator('#revert').click();
  assert.equal(await page.locator('#correction').isVisible(), false);
  assert.equal(await page.locator('#agree').isDisabled(), false);

  // A reload restores the confirmed clip and reopens the first clip still to review.
  await page.reload();
  await waitForVideo();
  assert.match(await page.locator('#notice').textContent(), /1件復元/);
  assert.equal(await stateOf('clip_009'), 'confirmed');
  assert.equal(await title(), 'clip_012');

  // Pick the deciding shot on the timeline: the pair follows the shot's side.
  await page.keyboard.press('x');
  await page.locator('#cause-choices button[data-value="out_long"]').click();
  await page.locator('#track .marker[data-contact="e090"]').click();
  assert.equal(await pressed('#contact-choices button[data-value="e090"]'), 'true');
  assert.equal(await pressed('#side-choices button[data-value="A"]'), 'true');
  await page.locator('#track .marker[data-contact="e095"]').click();
  assert.equal(await pressed('#side-choices button[data-value="B"]'), 'true');
  assert.match(await page.locator('#correction-problem').textContent(), /根拠/);
  await page.locator('#phrase-choices button', {hasText:'ベースラインの外に落ちた'}).click();
  assert.equal(await page.locator('#correction-problem').textContent(), '');
  await page.keyboard.press('Control+Enter');
  await page.waitForFunction(() => document.querySelector('#clip-title small').textContent === 'clip_030');
  assert.equal(await stateOf('clip_012'), 'corrected');

  // clip_030 has no pair mapping: the card says so instead of guessing.
  assert.equal(await page.locator('#ai-cause').textContent(), '判定できない');
  assert.match(await page.locator('#ai-flow').textContent(), /決め手の打球なし→得点したペアが不明/);
  await page.keyboard.press('Enter');
  assert.equal(await page.locator('#remaining').textContent(), '残り 0件');
  assert.equal(await page.locator('#done').isVisible(), true);
  assert.equal(await page.locator('#save').isDisabled(), false);

  // A save error names the clip and opens it.
  await page.route('**/review', route => route.fulfill({
    status:400, contentType:'application/json',
    body:JSON.stringify({detail:'Invalid match point match_001/clip_012: Terminal frame/time disagrees with the annotation timeline'}),
  }));
  await page.locator('#save').click();
  await page.locator('#notice button', {hasText:'clip_012 を開く'}).click();
  assert.equal(await title(), 'clip_012');
  assert.match(await page.locator('#notice').textContent(), /終わりの時点が注釈と合いません/);
  await page.unroute('**/review');

  // Every correction posts the same entry the previous page posted for the same inputs.
  for (const scenario of SCENARIOS) {
    const fresh = await newEntry(scenario);
    const previous = await oldEntry(raw, data, scenario);
    assert.deepEqual(fresh, previous, `Same correction for ${JSON.stringify(scenario)}`);
    assert.equal(fresh.provenance, 'human_corrected');
  }

  // The real save into the disposable match clears the drafts and locks the page.
  await page.evaluate(() => localStorage.clear());
  await page.goto(base);
  await page.keyboard.press('Enter');
  await page.waitForFunction(() => document.querySelector('#clip-title small').textContent === 'clip_012');
  await page.keyboard.press('x');
  await applyNew({cause:'out_long', note:'ベースラインの外'});
  // Enter straight after Ctrl+Enter, while the note field still had the focus, confirms the next clip.
  await page.keyboard.press('Control+Enter');
  await page.keyboard.press('Enter');
  assert.equal(await title(), 'clip_030');
  assert.equal(await stateOf('clip_030'), 'confirmed');
  page.on('request', request => { if (request.url().endsWith('/review')) posted = request.postDataJSON(); });
  await page.locator('#save').click();
  await page.waitForFunction(() => document.querySelector('#notice').className === 'success');
  assert.match(await page.locator('#notice').textContent(), /保存しました/);
  assert.equal(await page.evaluate(() => Object.keys(localStorage).filter(key => key.startsWith('tennis-lab/point-outcome-review/')).length), 0);
  assert.equal(await page.locator('#agree').isDisabled(), true);
  assert.deepEqual(errors, []);
} finally {
  await browser.close();
  if (posted === null) {
    server.kill('SIGINT');
    await exited;
  }
}
assert.equal(await exited, 0, stderr);
assert.deepEqual(JSON.parse(stdout.trim()), posted, 'The disposable match stores the posted round');
console.log('point outcome review browser test passed');
