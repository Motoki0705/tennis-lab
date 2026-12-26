// Read-only review of local Web, Meiji and TrackNet clips. Never launches inference or modifies data.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const { chromium } = require(process.env.PLAYWRIGHT_MODULE || "playwright");
const url = process.env.DETECTION_URL || "http://127.0.0.1:8776";
const out = process.env.SCREENSHOT_DIR || "/tmp/ball-dataset-review";
const samples = [
  { name: "interpolated", clip: "meiji/video_000/clip_000/cam0", frame: 21, state: "interpolated", supervision: "reference" },
  { name: "unresolved", clip: "meiji/video_000/clip_000/cam0", frame: 86, state: "unresolved", supervision: "reference" },
  { name: "estimated", clip: "tracknet/game1/Clip1", frame: 83, state: "occlusion_estimated", supervision: "reference" },
];
fs.mkdirSync(out, { recursive: true });
(async () => {
  const browser = await chromium.launch({
    headless: true,
    executablePath: process.env.CHROMIUM_PATH || chromium.executablePath(),
    args: ["--no-sandbox"],
  });
  try {
    const page = await browser.newPage({ viewport: { width: 1440, height: 1000 } });
    const errors = [];
    let inferenceRequests = 0;
    page.on("pageerror", (error) => errors.push(error.message));
    page.on("request", (request) => { if (request.url().endsWith("/api/infer")) inferenceRequests++; });
    // Opening a dataset must not start the optional annotation census.
    const catalogReady = page.waitForResponse(
      response => new URL(response.url()).pathname === "/api/catalog",
      {timeout: 30000},
    );
    await page.goto(url);
    const catalog = await (await catalogReady).json();
    await page.waitForFunction(() => document.getElementById("empty").hidden, null, {timeout: 60000});
    const selectDataset = async (id) => {
      const dataset = catalog.datasets.find((d) => d.id === id);
      assert.ok(dataset?.available, `requires the real ${id} dataset`);
      const button = page.locator("#datasets .dataset").filter({
        has: page.getByText(dataset.label, {exact: true}),
      });
      if (!(await button.evaluate(el => el.classList.contains("selected")))) {
        await page.fill("#scene-search", "");
        await button.click();
        await page.waitForFunction(id => document.getElementById("view").dataset.scene?.startsWith(id + "::"), id, {timeout: 60000});
      }
      return dataset;
    };
    assert.equal(catalog.browse, true);
    assert.ok(catalog.datasets.every(d => !d.overview));
    await selectDataset("web");
    await page.fill("#scene-search", "0pIbqXVaV04__a692db01231f6d30__f000008053");
    await page.selectOption("#review-state-filter", "short_gap");
    await page.waitForFunction(() => document.querySelector("#filmstrip [aria-current=true]")?.textContent.includes("f121 不明"));
    await page.click("#next-run");
    await page.waitForFunction(() => document.querySelector("#filmstrip [aria-current=true]")?.textContent.includes("f133 不明"));
    assert.equal(await page.locator("#filmstrip button").count(), 5);
    assert.match(await page.locator("#source-note").textContent(), /中心/);
    await page.click("#verdicts button:last-child");
    await page.fill("#mark-note", "確認用");
    await page.click("#next-run");
    await page.waitForFunction(() => document.querySelector("#view").dataset.frame === "154");
    assert.equal(await page.inputValue("#mark-note"), "");
    await page.click("#marks-open");
    await page.click("#marks-list button");
    await page.waitForFunction(() => document.querySelector("#view").dataset.frame === "133");
    assert.equal(await page.inputValue("#mark-note"), "確認用");
    await page.click("#replay");
    await page.waitForFunction(() => document.querySelector("#replay").textContent === "元に戻る");
    await page.waitForFunction(() => document.querySelector("#replay").textContent === "前後を再生" &&
      document.querySelector("#view").dataset.frame === "133");
    const link = await page.getAttribute("#frame-link", "href");
    await page.goto(new URL(link, url).href);
    await page.waitForFunction(() => document.querySelector("#view").dataset.frame === "133");
    assert.equal(await page.inputValue("#mark-note"), "確認用");
    await page.click("#gallery-open");
    await page.waitForFunction(() => document.querySelectorAll("#gallery-grid button:enabled").length === 12);
    const tile = page.locator("#gallery-grid button").first();
    const chosen = (await tile.textContent()).slice(1);
    await tile.click();
    await page.waitForFunction(f => document.querySelector("#view").dataset.frame === f, chosen);
    assert.equal(await page.inputValue("#mark-note"), "");
    await page.click("#timeline-detail summary");
    await page.waitForSelector(".play-track");
    await page.click("#timeline-detail summary");
    const dataset = await selectDataset("meiji");
    const completion = page.waitForResponse(async response =>
      new URL(response.url()).pathname === "/api/review-overview" && !!(await response.json()).overview, { timeout: 90000 });
    await page.click("#dataset-overview-open");
    const totals = (await (await completion).json()).overview;
    await page.waitForSelector("#dataset-overview .overview-total");
    const overview = await page.locator("#dataset-overview").textContent();
    for (const value of [dataset.count, totals.counts.frames])
      assert.ok(overview.includes(value.toLocaleString("ja-JP")));
    assert.match(overview, /frame数|フレーム/);
    assert.match(overview, /instance数/);
    assert.match(overview, /派生playerデータ/);
    if (catalog.player_datasets?.some(player => player.available && player.ball_dataset === dataset.id))
      assert.match(overview, /ボールの教師とは別/);
    await page.screenshot({path: path.join(out, "after-overview.png")});
    await page.click("#dataset-overview-close");
    const select = async (sample) => {
      await page.fill("#scene-search", sample.clip);
      await page.locator(".scene").filter({hasText: sample.clip}).first().click();
      await page.waitForFunction((clip) => document.getElementById("view").dataset.scene?.endsWith(`::${clip}`), sample.clip, {timeout: 60000});
      await page.locator("#seek").evaluate((el, frame) => {
        el.value = String(frame); el.dispatchEvent(new Event("input"));
      }, sample.frame);
      await page.waitForFunction((frame) => document.getElementById("view").dataset.frame === String(frame), sample.frame, {timeout: 60000});
    };
    const findings = [];
    for (const sample of samples) {
      const [source] = sample.clip.split("/");
      await selectDataset(source);
      await select(sample);
      assert.equal(await page.locator("#view").getAttribute("data-supervision"), sample.supervision);
      const preview = await (await page.request.get(`${url}/api/preview?${new URLSearchParams({scene: `${source}::${sample.clip}`, start: sample.frame, count: 1})}`)).json();
      const item = preview.items[0];
      assert.ok(item.review.point_kinds.includes(sample.state));
      assert.match(await page.locator("#frame-supervision").textContent(), /採点対象外/);
      await page.screenshot({path: path.join(out, `after-${sample.name}.png`)});
      if (sample.state === "unresolved") {
        const unresolved = item.gt.points.filter((p) => p.state === "unresolved");
        assert.ok(unresolved.length > 0 && unresolved.every((p) => p.visible === false));
      }
      const review = await (await page.request.get(`${url}/api/review?${new URLSearchParams({scene: `${source}::${sample.clip}`})}`)).json();
      await page.selectOption("#review-jump-state", sample.state);
      const next = review.positions[sample.state].find((f) => f > sample.frame);
      if (next !== undefined) {
        await page.click("#review-jump-next");
        await page.waitForFunction((frame) => document.getElementById("view").dataset.frame === String(frame), next);
      }
      findings.push({...sample, annotation: item.review, next});
    }
    await selectDataset("meiji");
    await page.click("#reset-search");
    await page.selectOption("#source-filter", "meiji");
    await page.selectOption("#split-filter", "val");
    await page.selectOption("#review-state-filter", "unresolved");
    await page.waitForFunction(() => document.getElementById("view").dataset.scene?.includes("::meiji/video_000/") && document.getElementById("frame-point-kinds").textContent.includes("位置不明"), null, {timeout: 60000});
    assert.match(await page.locator("#scene-review-meta").textContent(), /Meiji · val/);
    const result = await (await page.request.get(`${url}/api/scenes?${new URLSearchParams({dataset: dataset.id, source: "meiji", split: "val", review_state: "unresolved"})}`)).json();
    await page.locator("#scan").waitFor({state:"hidden"});
    assert.equal(Number((await page.locator("#scene-count").textContent()).replaceAll(",", "")), result.total);
    for (const [width, height] of [[1440, 1000], [390, 844]]) {
      await page.setViewportSize({width, height});
      assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
      await page.click("#dataset-overview-open");
      assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
      await page.click("#dataset-overview-close");
    }
    assert.equal(inferenceRequests, 0);
    assert.deepEqual(errors, []);
    fs.writeFileSync(path.join(out, "dataset-review-browser.json"), JSON.stringify({url, viewport: {width:1440,height:1000}, dataset: dataset.id, findings, filter_count: result.total, errors, inference_requests: inferenceRequests}, null, 2));
    console.log("PASS real dataset composition, supervision states, filters, jumps, mobile bounds; no inference");
  } finally { await browser.close(); }
})().catch((error) => { console.error(error); process.exitCode = 1; });
