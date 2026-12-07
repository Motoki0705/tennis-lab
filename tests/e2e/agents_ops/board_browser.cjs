"use strict";

// Real browser interactions against a pytest-owned server, temporary DB and
// fake notification routes. No live parent is contacted.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const { chromium } = require("playwright");
const input = JSON.parse(fs.readFileSync(0, "utf8"));
const { url, rootId, recipient, body } = input;

async function saveExecution(page, name) {
  const dir = process.env.BOARD_BROWSER_ARTIFACT_DIR;
  if (dir) await page.screenshot({ path: path.join(dir, name + ".png") });
}

async function executionWorkflow(page) {
  const firstRequest = page.waitForResponse(`${url}/api/execution`);
  await page.locator('[data-view="execution"]').click();
  const initial = await (await firstRequest).json();
  assert.deepEqual(
    await page.locator(".tabs [data-view]").evaluateAll((nodes) => nodes.map((node) => node.dataset.view)),
    ["timeline", "execution", "questions", "waiting", "issues"],
  );
  assert.equal(await page.locator("#thread-pane").isVisible(), false);
  assert.equal(await page.locator("#compose").isVisible(), false);
  const toolbar = page.locator(".execution-toolbar");
  assert.equal(await toolbar.getByRole("button").count(), 1);
  assert.match(await toolbar.textContent(), /最終更新/);
  assert.doesNotMatch(await toolbar.textContent(), /ローカル|GitHub|Herdr|dispatcher/);

  const list = page.locator("#execution-list");
  const parent = list.locator('[data-entry="parent:o/r#1"]');
  const running = list.locator('[data-entry="child:o/r#1/11"]');
  const failed = list.locator('[data-entry="child:o/r#2/13"]');
  const drawer = page.locator("#execution-drawer");
  const content = page.locator("#execution-drawer-content");
  const groups = page.locator("#execution-groups");
  const counts = groups.locator("summary");
  await parent.waitFor();
  assert.match(await parent.textContent(), /#1.*掲示板の実況表示.*作業中.*一覧の表示と子の状態判定/);
  assert.equal(await parent.locator("time").getAttribute("datetime"), initial.parents[0].summary.messages[0].received_at);
  assert.equal(await parent.locator(".execution-action-note").textContent(), "以降1件非表示");
  assert.doesNotMatch(await parent.locator(".execution-action").textContent(), /##|\*|\|/);
  assert.equal(await failed.locator(".execution-action").textContent(), "学習ジョブの終了理由をログで確認しました。");
  assert.equal(await failed.locator(".execution-action-note").textContent(), "以降1件非表示");
  assert.equal(await failed.locator(".execution-action-meta time").getAttribute("datetime"),
    initial.parents[1].children[0].summary.messages[0].received_at);
  assert.equal(await parent.locator(".execution-action").evaluate((node) =>
    node.scrollWidth > node.clientWidth && getComputedStyle(node).whiteSpace === "nowrap"), true);
  assert.deepEqual(await list.locator(".execution-children button").evaluateAll((nodes) =>
    nodes.map((node) => node.dataset.entry.split("/").at(-1))), ["11", "14", "20", "13"]);
  assert.deepEqual(await counts.locator("span").allTextContents(), [
    "ターン終了 1", "依存待ち 1", "委任予約済み・未起動 1", "未委任 1", "状態不明 1",
  ]);
  assert.equal(await page.locator("#execution-grouped-children").isVisible(), false);
  assert.equal(await drawer.isVisible(), false);
  assert.equal(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), true);
  await saveExecution(page, "board-execution-mobile");
  await page.setViewportSize({ width: 1440, height: 900 });
  await saveExecution(page, "board-execution");
  await page.setViewportSize({ width: 390, height: 844 });

  // Keep both the native disclosure state and the selected detail over a poll.
  await counts.press("Space");
  assert.equal(await page.locator("#execution-grouped-children").isVisible(), true);
  const parentGroups = page.locator(".execution-grouped-parent");
  const groupHeadings = await parentGroups.locator("h3").allTextContents();
  assert.equal(groupHeadings.length, 2);
  assert.ok(groupHeadings[0].includes(`${initial.parents[0].roster.name}　#1`));
  assert.ok(groupHeadings[1].includes(`${initial.parents[1].roster.name}　#2`));
  assert.equal(await parentGroups.nth(1).locator('[data-entry="child:o/r#2/18"]').count(), 1);
  await running.press("Enter");
  await drawer.waitFor();
  assert.equal(await drawer.evaluate((node) => getComputedStyle(node).position), "absolute");
  assert.equal(await list.evaluate((node) => node.inert), true);
  assert.match(await drawer.textContent(), /gpt-6.1-sol · max/);
  assert.match(await drawer.textContent(), /判定根拠.*runner.result/s);
  assert.match(await drawer.textContent(), /時刻未取得.*非表示（秘匿検査）/s);
  assert.ok((await drawer.textContent()).includes("<img src=x onerror=alert(1)>"));
  assert.equal(await drawer.locator("img").count(), 0);
  await saveExecution(page, "board-execution-detail-mobile");
  const scroll = (locator) => locator.evaluate((node) => {
    node.scrollTop = 85;
    return node.scrollTop;
  });
  const listScroll = await scroll(list);
  // Narrow viewport guarantees an independently scrollable details pane.
  await page.setViewportSize({ width: 390, height: 610 });
  const detailScroll = await scroll(content);
  assert.ok(listScroll > 0 && detailScroll > 0, "both regions scroll");

  const newer = structuredClone(initial);
  newer.observed_at = new Date(Date.parse(initial.observed_at) + 10_000).toISOString();
  newer.parents[0].herdr.session.state = "idle";
  newer.parents[0].summary.messages.push({
    ...newer.parents[0].summary.messages[0],
    text: "更新後はテスト結果を確認しています。",
    received_at: newer.observed_at,
  });
  newer.parents[0].summary.action = {
    ...newer.parents[0].summary.action,
    text: "更新後はテスト結果を確認しています。",
    received_at: newer.observed_at,
    hidden_after: 0,
  };
  newer.parents[0].children[0].summary.messages.push({
    ...newer.parents[0].children[0].summary.messages[0],
    text: "更新後の子の実行記録",
  });
  const pollRoute = (route) => route.fulfill({ json: newer });
  await page.route(`${url}/api/execution`, pollRoute);
  await page.clock.runFor(10_000);
  await drawer.getByText("更新後の子の実行記録", { exact: true }).waitFor({ state: "attached" });
  assert.match(await parent.textContent(), /待機中.*更新後はテスト結果を確認/);
  assert.equal(await list.locator("#execution-parents > li").first().getAttribute("data-row"), "parent:o/r#1");
  assert.equal(await running.getAttribute("aria-expanded"), "true");
  assert.equal(await groups.evaluate((node) => node.open), true);
  assert.equal(await list.evaluate((node) => node.scrollTop), listScroll);
  assert.equal(await content.evaluate((node) => node.scrollTop), detailScroll);
  await page.unroute(`${url}/api/execution`, pollRoute);
  await page.locator("#close-execution-drawer").press("Escape");
  assert.equal(await drawer.isVisible(), false);
  assert.equal(await running.evaluate((node) => document.activeElement === node), true);

  await page.setViewportSize({ width: 1150, height: 844 });
  const listWidth = await list.evaluate((node) => node.clientWidth);
  await parent.press("Enter");
  assert.ok((await drawer.textContent()).includes(initial.parents[0].summary.messages[0].text));
  assert.equal(await list.evaluate((node) => node.clientWidth), listWidth);
  assert.equal(await drawer.evaluate((node) => getComputedStyle(node).position), "absolute");
  await page.locator("#close-execution-drawer").click();
  await page.setViewportSize({ width: 1440, height: 900 });
  await counts.press("Enter");
  await running.click();
  const [listBox, drawerBox] = await Promise.all([list.boundingBox(), drawer.boundingBox()]);
  assert.ok(drawerBox.x >= listBox.x + listBox.width - 1);
  await toolbar.getByRole("button", { name: "更新", exact: true }).click();
  await drawer.getByText("Issue 未完了（OPEN）", { exact: true }).waitFor();
  assert.equal(await drawer.getByRole("link", { name: "PR #88" }).getAttribute("href"),
    "https://github.com/o/r/pull/88");
  assert.equal(await running.getAttribute("aria-expanded"), "true");
  await page.locator("#close-execution-drawer").click();
  await counts.press("Space");
  assert.match(await counts.textContent(), /完了 2/);
  await page.setViewportSize({ width: 1440, height: 1050 });
  await list.evaluate((node) => { node.scrollTop = 0; });
  await counts.blur();
  await saveExecution(page, "board-execution-groups");
}

async function main() {
  const browser = await chromium.launch({
    headless: true,
    ...(process.env.BOARD_BROWSER_EXECUTABLE
      ? { executablePath: process.env.BOARD_BROWSER_EXECUTABLE }
      : {}),
  });
  try {
    const page = await browser.newPage({
      viewport: { width: 1440, height: 1000 },
    });
    const errors = [],
      external = [],
      writes = [];
    const apiReads = new Set();
    await page.clock.install();
    page.on("pageerror", (error) => errors.push(error.message));
    page.on("console", (message) => {
      // Chromium may request an implicit favicon; it is not a board asset.
      const favicon =
        message.location().url === `${url}/favicon.ico` &&
        message.text().includes("404");
      if (
        message.type() === "error" &&
        !message.text().includes("503") &&
        !favicon
      )
        errors.push(message.text());
    });
    page.on("request", (request) => {
      if (!request.url().startsWith(url + "/")) external.push(request.url());
      if (request.method() === "POST") writes.push(request.url());
      const pathname = new URL(request.url()).pathname;
      if (request.method() === "GET" && pathname.startsWith("/api/"))
        apiReads.add(pathname);
    });
    await page.goto(url);
    await page.waitForSelector(`#feed article[data-post-id="${rootId}"]`);
    assert.deepEqual([...apiReads], ["/api/changes"]);
    assert.equal(
      await page.locator(".route, .delivery-summary, .post-footer").count(),
      0,
    );
    assert.ok(
      await page.locator(".topbar").evaluate((node) => node.offsetHeight <= 44),
    );
    assert.ok(
      await page
        .locator(".feed-pane .pane-heading")
        .evaluate((node) => node.offsetHeight <= 42),
    );
    assert.ok(
      await page
        .locator("#feed-scroll")
        .evaluate((node) => node.clientHeight > innerHeight * 0.7),
    );
    assert.equal(
      await page.locator("#feed article").count(),
      1,
      "replies stay in threads",
    );
    assert.equal(
      await page.locator("#feed img").count(),
      0,
      "HTML is plain text",
    );
    assert.ok((await page.locator("#feed").textContent()).includes(body));
    assert.ok(
      (await page.locator("#feed .thread-link").textContent()).includes(
        "1件の返信",
      ),
    );
    await page.locator('[data-view="questions"]').click();
    const question = page.locator(`#feed article[data-post-id="${rootId}"]`);
    const openQuestion = question.getByRole("button", {
      name: "Dependency",
      exact: true,
    });
    await openQuestion.waitFor();
    assert.match(await question.locator("time").textContent(), /時間\d+分前$/);
    assert.ok((await question.locator(".party").textContent()).includes(input.sender));
    await openQuestion.click();
    await page.waitForSelector("#thread article:nth-of-type(2)");
    assert.equal(await page.locator("#thread article").count(), 2);
    assert.deepEqual(
      await page.locator("#thread .question-fields dd").allTextContents(),
      ["比較を追加するか", "A 現行（推奨）・B 追加", "合意済みのテストを進める"],
    );
    assert.match(await page.locator("#reply-target").textContent(), /質問に回答$/);
    const root = page.locator(`#thread article[data-post-id="${rootId}"]`);
    await root.hover();
    await root.getByRole("button", { name: "既読にする", exact: true }).click();
    await root
      .getByRole("button", { name: "既読にする", exact: true })
      .waitFor({ state: "detached" });
    const read = (
      await (await page.request.get(`${url}/api/thread/${rootId}`)).json()
    ).posts[0];
    assert.ok(read.recipients.find((p) => p.name === "human").read_at);
    assert.ok(
      (await root.locator(".read-receipt").getAttribute("title")).includes(
        "human",
      ),
    );
    assert.ok(
      (await root.locator(".read-receipt").textContent()).includes("👀"),
    );
    assert.deepEqual(
      read.reactions,
      [],
      "read receipts do not invent manual reactions",
    );
    assert.equal(
      read.recipients.find((p) => p.name === "human").response_state,
      null,
    );
    await root.hover();
    await root
      .getByRole("button", { name: "スタンプを追加", exact: true })
      .click();
    await root.getByRole("button", { name: "いいね", exact: true }).click();
    const reaction = root.locator('.reaction[aria-pressed="true"]');
    await reaction.waitFor();
    assert.equal(await reaction.getAttribute("title"), "human");
    await reaction.click();
    await reaction.waitFor({ state: "detached" });

    // Thread drafts are associated with the selected post, including clearing.
    const replyInput = page.locator("#reply-body");
    await replyInput.fill("返信の下書き");
    const secondId = await page
      .locator("#thread article")
      .nth(1)
      .getAttribute("data-post-id");
    await page.locator(`#thread article[data-post-id="${secondId}"]`).hover();
    await page
      .locator(`#thread article[data-post-id="${secondId}"] .reply-action`)
      .click();
    await page.waitForFunction(
      (id) => state.selected === id && state.threadId,
      secondId,
    );
    assert.equal(await replyInput.inputValue(), "");
    await root.hover();
    await page
      .locator(`#thread article[data-post-id="${rootId}"] .reply-action`)
      .click();
    await page.waitForFunction(
      (id) => state.selected === id && state.threadId,
      rootId,
    );
    assert.equal(await replyInput.inputValue(), "返信の下書き");
    await replyInput.fill("ブラウザから返信しました");
    await replyInput.press("Enter");
    await page.waitForFunction(
      () => document.querySelectorAll("#thread article").length === 3,
    );
    // A read poll can observe the committed reply while POST still waits for
    // notification delivery. Wait for the submission itself before its reset.
    await page.waitForFunction(() => !composers.reply.busy);
    assert.equal(await replyInput.inputValue(), "");
    assert.equal(await page.locator("#reply-target").textContent(), "回答済み");
    assert.equal(await page.locator("#reply-send").isDisabled(), true);
    const thread = (
      await (await page.request.get(`${url}/api/thread/${rootId}`)).json()
    ).posts;
    assert.equal(thread.at(-1).sender.name, "human");
    assert.equal(thread.at(-1).in_reply_to, rootId);
    assert.equal(thread.at(-1).resolves, rootId);
    assert.equal(thread.at(-1).recipients[0].name, input.sender);
    assert.equal(
      thread[0].recipients.find((p) => p.name === "human").response_state,
      "answered",
    );
    await page.locator("#close-thread").click();
    await page.locator("#thread-pane").waitFor({ state: "hidden" });
    await question.waitFor({ state: "detached" });
    await page.locator('[data-view="timeline"]').click();

    // Autocomplete accepts a candidate; IME Enter never sends; Shift+Enter
    // inserts a line break. Failures preserve input and are not auto-retried.
    const compose = page.locator("#compose-body");
    const initialHeight = await compose.evaluate((node) => node.offsetHeight);
    assert.ok(initialHeight <= 40, "composer starts at one line");
    await compose.fill(
      Array(15).fill("長いメッセージを入力します。").join("\n"),
    );
    const grownHeight = await compose.evaluate((node) => node.offsetHeight);
    assert.ok(grownHeight > initialHeight * 2 && grownHeight <= 220);
    await compose.fill("短文");
    assert.equal(
      await compose.evaluate((node) => node.offsetHeight),
      initialHeight,
    );
    await compose.fill(`@${recipient.slice(0, 2)}`);
    await page.locator("#compose-suggestions").waitFor({ state: "visible" });
    const before = writes.length;
    await compose.press("Enter");
    assert.equal(await compose.inputValue(), `@${recipient} `);
    assert.equal(writes.length, before);
    await page.keyboard.insertText("入力確認");
    await compose.press("Shift+Enter");
    await page.keyboard.insertText("二行目です");
    await compose.evaluate((node) =>
      node.dispatchEvent(
        new KeyboardEvent("keydown", {
          key: "Enter",
          isComposing: true,
          bubbles: true,
        }),
      ),
    );
    assert.equal(writes.length, before);
    const draft = await compose.inputValue();
    await page.route(`${url}/api/posts`, (route) =>
      route.fulfill({
        status: 503,
        contentType: "application/json",
        body: '{"detail":"unavailable"}',
      }),
    );
    await compose.press("Enter");
    await page.locator("#compose-error").waitFor({ state: "visible" });
    assert.equal(await compose.inputValue(), draft);
    await page.unroute(`${url}/api/posts`);
    const posted = page.waitForResponse(
      (res) =>
        res.url() === `${url}/api/posts` && res.request().method() === "POST",
    );
    await compose.press("Enter");
    const saved = (await (await posted).json()).post;
    await page.waitForFunction(
      () => document.getElementById("compose-body").value === "",
    );
    assert.equal(
      await compose.evaluate((node) => node.offsetHeight),
      initialHeight,
    );
    assert.equal(saved.body, draft);
    assert.equal(saved.sender.name, "human");
    assert.deepEqual(
      saved.recipients.map((p) => p.name),
      [recipient],
    );
    assert.equal(writes.filter((u) => u === `${url}/api/posts`).length, 2);
    const card = page.locator(`#feed article[data-post-id="${saved.id}"]`);
    await card.waitFor();
    assert.equal(await card.locator(".mention").textContent(), `@${recipient}`);

    // Switching recipients keeps drafts separate. A channel recipient is
    // explicit in the composer and persisted as the post's actual recipient.
    await compose.fill("全体の下書き");
    await page
      .locator("#roster .roster-button")
      .filter({ hasText: recipient })
      .click();
    assert.equal(await compose.inputValue(), "");
    assert.ok(
      (await page.locator("#compose-hint").textContent()).includes(recipient),
    );
    await compose.fill("個別の下書き");
    await page.locator("#all-channel").click();
    assert.equal(await compose.inputValue(), "全体の下書き");
    await page
      .locator("#roster .roster-button")
      .filter({ hasText: recipient })
      .click();
    assert.equal(await compose.inputValue(), "個別の下書き");
    await compose.fill("");
    await page.locator("#all-channel").click();
    await compose.fill("");
    await page.locator("#search").fill("存在しない会話");
    assert.equal(await page.locator("#feed article").count(), 0);
    await page.locator("#search").fill("");
    await page.locator('[data-view="waiting"]').click();
    assert.equal(await page.locator("#feed article").count(), 0);
    await page.locator('[data-view="timeline"]').click();
    await card.hover();
    await page
      .locator(`#feed article[data-post-id="${saved.id}"] .reply-action`)
      .click();
    await page.waitForFunction((id) => state.threadId === id, saved.id);
    // Roster failures retain the previous display and remain visible until
    // the next explicit refresh. Background pages stop polling entirely.
    const rosterCount = await page.locator("#roster .roster-button").count();
    await page.route("**/api/changes?**", async (route) => {
      if (new URL(route.request().url()).searchParams.has("refresh_roster"))
        await route.fulfill({
          status: 503,
          contentType: "application/json",
          body: '{"detail":"unavailable"}',
        });
      else await route.continue();
    });
    await page.locator("#refresh-roster").click();
    await page.locator("#error").waitFor({ state: "visible" });
    await page.waitForTimeout(3200);
    assert.ok(await page.locator("#error").isVisible());
    assert.equal(
      await page.locator("#roster .roster-button").count(),
      rosterCount,
    );
    await page.unroute("**/api/changes?**");
    await page.locator("#refresh-roster").click();
    await page.locator("#error").waitFor({ state: "hidden" });
    await page.evaluate(() => {
      Object.defineProperty(document, "visibilityState", {
        value: "hidden",
        configurable: true,
      });
      document.dispatchEvent(new Event("visibilitychange"));
    });
    let polls = 0;
    const countPolls = (request) => {
      if (request.url().includes("/api/changes")) polls++;
    };
    page.on("request", countPolls);
    await page.waitForTimeout(3200);
    assert.equal(polls, 0);
    await page.evaluate(() => {
      Object.defineProperty(document, "visibilityState", {
        value: "visible",
        configurable: true,
      });
      document.dispatchEvent(new Event("visibilitychange"));
    });
    await page.waitForResponse((res) => res.url().includes("/api/changes"));
    page.off("request", countPolls);
    assert.equal(
      await page.evaluate(
        () => document.querySelector(".topbar").getBoundingClientRect().top,
      ),
      0,
      "the app header must stay on screen",
    );
    if (process.env.BOARD_BROWSER_ARTIFACT_DIR) {
      fs.mkdirSync(process.env.BOARD_BROWSER_ARTIFACT_DIR, { recursive: true });
      await page.screenshot({
        path: path.join(
          process.env.BOARD_BROWSER_ARTIFACT_DIR,
          "board-desktop.png",
        ),
      });
    }
    await page.setViewportSize({ width: 390, height: 844 });
    assert.ok(await page.locator("#reply-body").isVisible());
    assert.equal(
      await page.evaluate(
        () => document.documentElement.scrollWidth <= innerWidth,
      ),
      true,
    );
    if (process.env.BOARD_BROWSER_ARTIFACT_DIR)
      await page.screenshot({
        path: path.join(
          process.env.BOARD_BROWSER_ARTIFACT_DIR,
          "board-mobile.png",
        ),
      });
    await page.locator("#close-thread").click();
    assert.ok(await compose.isVisible());
    assert.equal(
      await page.evaluate(
        () => document.documentElement.scrollWidth <= innerWidth,
      ),
      true,
    );
    await executionWorkflow(page);
    assert.deepEqual(external, [], "no external assets or requests");
    assert.deepEqual(errors, [], "no JavaScript or CSP errors");
    console.log(
      "browser interactions passed: compose, reply, reactions, read, mentions, IME, failure drafts, filters, execution list, mobile, CSP",
    );
  } finally {
    await browser.close();
  }
}
main().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
