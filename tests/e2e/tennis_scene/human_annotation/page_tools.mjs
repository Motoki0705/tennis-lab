// Shared steps for the browser tests of the annotation page, started by test_browser.py.
// The recordings are synthetic: every picture says in its pixels which frame of which
// recording it is and at what moment it was taken, so nothing the page claims is taken on trust.
import assert from 'node:assert/strict';
import {createRequire} from 'node:module';

const {chromium} = createRequire(import.meta.url)(process.env.PLAYWRIGHT_MODULE ?? 'playwright');
const base = process.env.HUMAN_ANNOTATION_TEST_URL;
export const facts = JSON.parse(process.env.SYNTHETIC_MATCH);

export async function open({match, readOnly, viewport = {width: 1440, height: 900}}) {
  assert.ok(base, 'HUMAN_ANNOTATION_TEST_URL must point to a disposable match');
  const browser = await chromium.launch(process.env.CHROMIUM_PATH ? {executablePath: process.env.CHROMIUM_PATH} : {});
  const context = await browser.newContext({viewport, acceptDownloads: true}), page = await context.newPage();
  page.setDefaultTimeout(30000);
  const problems = [], writes = [];
  page.on('pageerror', error => problems.push(error.stack));
  page.on('console', message => { if (message.type() === 'error' && !/Failed to load resource/.test(message.text())) problems.push(message.text()); });
  page.on('request', request => { if (request.method() !== 'GET') writes.push(`${request.method()} ${new URL(request.url()).pathname}`); });
  const project = async () => (await page.request.get(`${base}/api/project`)).json();
  const before = await project();
  assert.equal(before.match_id, match, 'This test edits and deletes: never run it on a real match');
  assert.equal(before.read_only, readOnly);
  const ready = () => page.waitForFunction(() => !document.getElementById('starting'));
  await page.goto(base); await ready();

  const press = async (...keys) => { for (const key of keys) await page.keyboard.press(key); };
  const text = selector => page.textContent(selector);
  // Until the saved match satisfies the condition and the page has drawn it.
  async function until(condition) {
    for (let last = Date.now() + 30000; ;) {
      const current = await project();
      if (condition(current)) {
        await page.waitForFunction(() => document.getElementById('saved').textContent === '保存済み');
        await page.evaluate(() => new Promise(drawn => requestAnimationFrame(() => requestAnimationFrame(drawn))));
        return current;
      }
      assert.ok(Date.now() < last, `never saved: ${condition}\n${JSON.stringify(current).slice(0, 2000)}`);
      await page.waitForTimeout(50);
    }
  }
  // What is on screen, read from the pixels, next to what the page says about it.
  const pictures = () => page.evaluate(({rows, left, block, bits, width, height}) => [...document.querySelectorAll('.view:not([hidden])')].map(view => {
    const still = view.querySelector('canvas'), canvas = Object.assign(document.createElement('canvas'), {width, height}), drawing = canvas.getContext('2d');
    drawing.drawImage(still.hidden ? view.querySelector('video') : still, 0, 0, width, height);
    const read = top => Array.from({length: bits}, (_, bit) => drawing.getImageData(left + block * bit + block / 2, top + block, 1, 1).data[1] > 128 ? 1 : 0)
      .reduce((number, bit) => number * 2 + bit, 0);
    return {camera: view.dataset.camera, outside: view.classList.contains('outside'), frame: read(rows.frame), moment: read(rows.moment), says: Number(view.dataset.frame)};
  }), facts.picture);
  // Waits for the paused pictures of a shared time and checks each of them against the pixels.
  // `atOnce`: right after a small step the server's picture counts too, before the <video> follows.
  async function showing(time, {atOnce = false} = {}) {
    const {sources} = await project();
    const frames = Object.fromEntries(sources.map(source => [source.camera_id, Math.round((time + source.offset_sec) * source.fps)]));
    await page.waitForFunction(([expected, atOnce]) => [...document.querySelectorAll('.view:not([hidden])')].every(view => view.classList.contains('outside')
      || (Number(view.dataset.frame) === expected[view.dataset.camera] && (atOnce || view.dataset.picture === 'video'))), [frames, atOnce]).catch(async error => {
      console.error(`expected ${JSON.stringify(frames)}, but the page shows`, await page.evaluate(() => ({time: document.getElementById('time').value,
        notices: [...document.querySelectorAll('.notice span')].map(notice => notice.textContent),
        views: [...document.querySelectorAll('.view:not([hidden])')].map(view => { const {currentTime, readyState, seeking, networkState, error} = view.querySelector('video');
          return {...view.dataset, currentTime, readyState, seeking, networkState, error: error?.message}; })})));
      throw error;
    });
    const seen = await pictures();
    for (const {camera, outside, frame} of seen) if (!outside) assert.equal(frame, frames[camera], `${camera} at ${time}`);
    return seen;
  }
  const go = async time => { await page.fill('#time', time); await press('Enter'); };
  const row = name => page.locator(`#clips [data-clip="${name}"]`);
  const selected = name => page.waitForFunction(clip => document.querySelector('#clips .active')?.dataset.clip === clip, name);
  const noticed = pattern => page.waitForFunction(source => [...document.querySelectorAll('.notice span')].some(notice => new RegExp(source).test(notice.textContent)), pattern.source);
  const shows = (selector, pattern) => page.waitForFunction(([where, source]) => new RegExp(source).test(document.querySelector(where)?.textContent), [selector, pattern.source]);
  // The in-page confirmation: checks what it says, then agrees or not.
  async function answer(accept, ...mentions) {
    await page.waitForSelector('#confirm[open]');
    const lines = await text('#confirm-lines');
    for (const mention of mentions) assert.ok(lines.includes(mention), `${mention} is missing in: ${lines}`);
    await press(accept ? 'Enter' : 'Escape');
    await page.waitForSelector('#confirm', {state: 'hidden'});
  }
  const streamed = () => page.locator('.view').evaluateAll(views => views.filter(view => view.querySelector('video').hasAttribute('src')).map(view => view.dataset.camera));
  return {answer, base, browser, context, go, noticed, page, pictures, press, problems, project, ready, row, selected, showing, shows, streamed, text, until, writes};
}
