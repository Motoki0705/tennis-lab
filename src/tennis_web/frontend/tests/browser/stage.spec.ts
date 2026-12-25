import { expect, test, type Locator, type Page } from "@playwright/test";

import { bar, collectErrors, drawer, expectScene, jump, openAsFirstPlayer, replay, stage, stageColors, untidyWords } from "./match-page";

/** The 3D stage of the match page: what it shows for a section, a point and a form, and how it is played. */

// The CPU draws the 3D here, so it draws no more pixels than the tests need.
test.use({ deviceScaleFactor: 1 });

/** Keeps the stage at rest, for tests that are not about playing: a playing stage takes all of the CPU. */
const atRest = (page: Page) => page.emulateMedia({ reducedMotion: "reduce" });

const seconds = async (slider: Locator) => Number(await slider.inputValue());
/** The number of the ball in play, as the playback bar says it. */
const ballNow = async (page: Page) => Number((await page.getByTestId("replay-shot").textContent())!.match(/^(\d+)\//)?.[1] ?? 0);

/** Time for what needs many frames: a busy CPU draws about one in a second, and a frame moves the stage by a tenth of a second at most. */
const MANY_FRAMES = { timeout: 90_000 };

/** The stage draws a picture. */
async function expectPicture(page: Page) {
  await expect(stage(page)).toHaveAttribute("data-stage-phase", "ready");
  await expect.poll(() => stageColors(page), MANY_FRAMES).toBeGreaterThan(25);
}

test("the stage follows the section being read, and a chosen part keeps only its own shots there", async ({ page }, info) => {
  const errors = collectErrors(page);
  await atRest(page);
  const player = await openAsFirstPlayer(page);
  await expectPicture(page);

  await jump(page, "失点");
  await expectScene(page, `losses:${player}:all`);
  await expect(page.getByTestId("stage-title")).toHaveText("自分のミスで終わった球");
  await expectPicture(page);
  const kind = page.locator("[data-loss]").first();
  await kind.click();
  const loss = await kind.getAttribute("data-loss");
  await expectScene(page, `losses:${player}:${loss}`);
  const points = Number((await kind.textContent())!.match(/(\d+)点$/)![1]);
  await expect(page.locator("#section-losses").getByTestId("part-row")).toContainText(`${points}点`);

  await jump(page, "サーブ");
  await expectScene(page, `serve:${player}:all`);
  await page.screenshot({ path: info.outputPath(`${info.project.name}-serve.png`) });

  // Going back finds the part still chosen, and another player's own shots of it.
  await jump(page, "失点");
  await expectScene(page, `losses:${player}:${loss}`);
  const radios = page.getByRole("radiogroup", { name: "振り返る選手" }).getByRole("radio");
  const other = (await radios.nth(1).getAttribute("data-player"))!;
  await radios.nth(1).click();
  await expectScene(page, new RegExp(`:${other}:`));
  expect(errors).toEqual([]);
});

test("no words on the stage cover each other or go over its edge, in any section and from any side", async ({ page }) => {
  await atRest(page);
  await openAsFirstPlayer(page, "demo-003");
  const found: string[] = [];
  const scenes = { 数値: "key-numbers", 失点: "losses", ショット: "shots", 配置: "formation", 重要: "pressure", サーブ: "serve", 配球: "placement" };
  for (const [chip, scene] of Object.entries(scenes)) {
    await jump(page, chip);
    // The views change with the scene: a press on one that moves away would scroll the page.
    await expectScene(page, new RegExp(`^${scene}:`));
    for (const view of ["コートの後ろから", "横から", "真上から"]) {
      await stage(page).getByRole("radio", { name: view }).click();
      found.push(...(await untidyWords(page, "player-tag")).map((words) => `${chip}, ${view}: ${words}`));
    }
  }
  expect(found).toEqual([]);
});

test("both numbers of a form can be read, whichever measure is chosen and from any side", async ({ page }) => {
  await atRest(page);
  await openAsFirstPlayer(page, "demo-003");
  await jump(page, "フォーム");
  const found: string[] = [];
  const look = async (where: string) => found.push(...(await untidyWords(page, "measure-a")).map((words) => `${where}: ${words}`));
  const players = page.getByRole("radiogroup", { name: "振り返る選手" }).getByRole("radio");
  for (const player of [1, 0]) {
    await players.nth(player).click();
    for (const measure of await page.locator("[data-form-measure]").all()) {
      const id = await measure.getAttribute("data-form-measure");
      await measure.getByRole("button").click();
      await expectScene(page, new RegExp(`:${id}$`));
      await look(`player ${player}, ${id}`);
      // The arrows of the speed lie on the floor, where the controls are near.
      for (const view of id === "speed" ? ["横から", "後ろから", "真上から"] : []) {
        await stage(page).getByRole("radio", { name: view }).click();
        await look(`player ${player}, ${id}, ${view}`);
      }
    }
  }
  expect(found).toEqual([]);
});

test("the time of a point follows a finger or the mouse that is pressed anywhere on its line", async ({ page, isMobile }) => {
  await atRest(page);
  await openAsFirstPlayer(page);
  const slider = replay(page).getByRole("slider", { name: "再生位置" });
  await replay(page).getByRole("button", { name: "再生", exact: true }).click();
  const [start, end] = [Number(await slider.getAttribute("min")), Number(await slider.getAttribute("max"))];
  const line = (await slider.boundingBox())!;
  const touch = isMobile ? await page.context().newCDPSession(page) : null;
  const go = async (share: number, down: number, type: "touchStart" | "touchMove") => {
    const [x, y] = [line.x + line.width * share, line.y + line.height / 2 + down];
    if (touch) return void (await touch.send("Input.dispatchTouchEvent", { type, touchPoints: [{ x, y }] }));
    await page.mouse.move(x, y);
    if (type === "touchStart") await page.mouse.down();
  };
  const release = async () => void (touch ? await touch.send("Input.dispatchTouchEvent", { type: "touchEnd", touchPoints: [] }) : await page.mouse.up());
  const share = async () => (await seconds(slider) - start) / (end - start);
  await go(0.3, 0, "touchStart");
  await expect.poll(share).toBeCloseTo(0.3, 1);
  await expect(replay(page).getByRole("button", { name: "再生", exact: true })).toBeVisible();
  // It holds on to the line when the finger slips off it, and the page does not scroll along.
  const scrolled = await page.evaluate(() => window.scrollY);
  await go(0.6, 30, "touchMove");
  await go(0.8, 90, "touchMove");
  await expect.poll(share).toBeCloseTo(0.8, 1);
  await release();
  expect(await page.evaluate(() => window.scrollY)).toBe(scrolled);
  // The keyboard has the slider itself.
  await slider.focus();
  await page.keyboard.press("Home");
  expect(await seconds(slider)).toBe(start);
});

test("a point plays on the stage with its balls in step with the list, and closing it brings the section back", async ({ page }, info) => {
  const errors = collectErrors(page);
  const player = await openAsFirstPlayer(page);
  await jump(page, "失点");
  await page.locator("#section-losses").getByRole("button", { name: "ポイントで見る" }).click();
  await drawer(page).getByRole("list").getByRole("button").first().click();
  await expectScene(page, /^point:/);
  await expect(replay(page)).toBeVisible();
  const slider = replay(page).getByRole("slider", { name: "再生位置" });
  // It starts by itself and stops where it is told to.
  const started = await seconds(slider);
  await expect.poll(() => seconds(slider)).toBeGreaterThan(started + 0.3);
  await replay(page).getByRole("button", { name: "止める" }).click();
  await expect(replay(page).getByRole("button", { name: "再生", exact: true })).toBeVisible();
  const stopped = await seconds(slider);
  await page.waitForTimeout(400);
  expect(await seconds(slider)).toBe(stopped);

  // The bar steps through the balls; the list beside it marks the same one.
  const shots = drawer(page).locator("[data-shot]");
  const total = await shots.count();
  while (await replay(page).getByRole("button", { name: "前の球" }).isEnabled()) await replay(page).getByRole("button", { name: "前の球" }).click();
  for (let ball = await ballNow(page); ball < total; ball++) {
    if (ball > 0) await expect(drawer(page).locator('[data-shot][aria-current="true"]')).toHaveText(new RegExp(`^${ball}`));
    await replay(page).getByRole("button", { name: "次の球" }).click();
    await expect.poll(() => ballNow(page)).toBe(ball + 1);
  }
  // A ball chosen in the list is the one the stage goes to, from the moment before its contact on.
  await shots.nth(1).click();
  await expect.poll(() => ballNow(page)).toBe(2);
  await expect(shots.nth(1)).toHaveAttribute("aria-current", "true");

  await replay(page).getByRole("button", { name: "再生の速さ: 1倍" }).click();
  await replay(page).getByRole("button", { name: "再生の速さ: 1/2" }).click();
  await expect(replay(page).getByRole("button", { name: "再生の速さ: 1/4" })).toBeVisible();
  // While it plays, every press goes one ball further.
  await expect(replay(page).getByRole("button", { name: "止める" })).toBeVisible();
  const on = async (step: "前の球" | "次の球") => {
    await replay(page).getByRole("button", { name: step }).click();
    return ballNow(page);
  };
  expect([await on("前の球"), await on("次の球"), await on("次の球"), await on("前の球")]).toEqual([1, 2, 3, 2]);
  await atRest(page);
  for (const view of ["選手を追いかける", "選手の目線", "真上から", "コートの後ろから"]) {
    await stage(page).getByRole("radio", { name: view }).click();
    await expect(stage(page).getByRole("radio", { name: view })).toBeChecked();
    await expectPicture(page);
    await page.screenshot({ path: info.outputPath(`${info.project.name}-${view}.png`) });
  }

  await stage(page).getByRole("button", { name: "ポイントを閉じる" }).click();
  await expect(drawer(page)).toBeHidden();
  await expect(page).not.toHaveURL(/[?&]point=/);
  await expectScene(page, `losses:${player}:all`);
  expect(errors).toEqual([]);
});

/** Presses on the serves of the scene until one is met: they cross the middle of the picture. */
async function pressServe(page: Page, tap = false) {
  await expect(async () => {
    const box = (await stage(page).boundingBox())!;
    for (let row = 4; row <= 8; row++) {
      for (let column = 3; column <= 7; column++) {
        const [x, y] = [box.x + (box.width * column) / 10, box.y + (box.height * row) / 10];
        await (tap ? page.touchscreen.tap(x, y) : page.mouse.click(x, y));
        if (await page.getByTestId("stage-callout").getByRole("button", { name: "再生" }).isVisible()) return;
      }
    }
    throw new Error("No serve was met.");
  }).toPass();
}

test("a ball of a scene says what it was when it is pressed, and plays in its point", async ({ page, isMobile }) => {
  await atRest(page);
  await openAsFirstPlayer(page);
  await jump(page, "サーブ");
  await expectPicture(page);
  await pressServe(page, isMobile);
  const callout = page.getByTestId("stage-callout");
  await expect(callout).toContainText(/サーブ/);
  await callout.getByRole("button", { name: "再生" }).click();
  await expectScene(page, /^point:/);
  await expect(page).toHaveURL(/[?&]point=[^&]+&shot=/);
  await expect(drawer(page).getByTestId("point-detail")).toBeVisible();
  await expect(page.getByTestId("replay-shot")).toContainText(/\d+\/\d+/);
});

test("the form studio stands the chosen shots on one spot and shows the number of the chosen measure", async ({ page }, info) => {
  const errors = collectErrors(page);
  await openAsFirstPlayer(page, "demo-003");
  await jump(page, "フォーム");
  await expectScene(page, /^form:/);
  const section = page.locator("#section-form");
  const controls = page.getByTestId("swing-controls");
  // It swings into the contact and rests there.
  const time = controls.getByRole("slider", { name: "スイングの時刻" });
  await expect(time).toHaveAttribute("aria-valuetext", /打点の.*秒前/);
  await expect(time).toHaveAttribute("aria-valuetext", "打点", MANY_FRAMES);
  await expectPicture(page);

  const measures = section.locator("[data-form-measure]");
  for (const measure of await measures.all()) {
    await measure.getByRole("button").click();
    await expect(measure.getByRole("button")).toHaveAttribute("aria-pressed", "true");
    await expectScene(page, new RegExp(`:${await measure.getAttribute("data-form-measure")}$`));
    for (const of of ["a", "b"]) {
      const shown = (await measure.locator(`[data-lane="${of}"]`).getAttribute("aria-valuetext"))!;
      const tag = page.getByTestId(`measure-${of}`);
      // A shot whose measure is missing has no number on the stage either.
      if (shown.includes("測れていません")) await expect(tag).toHaveText("");
      else await expect(tag).toHaveText(shown.split("（")[0]);
    }
  }

  // Another shot of the lane, by the keyboard and by a press: the stage, the card below and the lane agree.
  const first = measures.first();
  const lane = first.locator('[data-lane="a"]');
  const before = await lane.getAttribute("data-shown-shot");
  await lane.focus();
  await page.keyboard.press("End");
  await expect(lane).not.toHaveAttribute("data-shown-shot", before!);
  await expect(lane).toHaveAttribute("aria-valuenow", (await lane.getAttribute("aria-valuemax"))!);
  await expect(page.getByTestId("measure-a")).toHaveText((await lane.getAttribute("aria-valuetext"))!.split("（")[0]);
  const card = section.locator('[data-form-shown="a"]');
  await expect(card).toContainText("選んだ1本");
  await page.keyboard.press("Home");
  await expect(lane).toHaveAttribute("aria-valuenow", "1");
  await card.getByRole("button", { name: /に戻す$/ }).click();
  await expect(card).toContainText("代表の1本");
  await expect(lane).toHaveAttribute("data-shown-shot", before!);
  await page.screenshot({ path: info.outputPath(`${info.project.name}-form.png`) });

  // Next to each other instead of over each other, and through the swing.
  await controls.getByRole("radio", { name: "並べる" }).click();
  await expect(controls.getByRole("radio", { name: "並べる" })).toBeChecked();
  await expectPicture(page);
  await page.screenshot({ path: info.outputPath(`${info.project.name}-form-beside.png`) });
  await controls.getByRole("button", { name: "スイングを再生" }).click();
  await expect(time).not.toHaveAttribute("aria-valuetext", "打点");
  await controls.getByRole("button", { name: "打点", exact: true }).click();
  await expect(time).toHaveAttribute("aria-valuetext", "打点");

  await card.getByRole("button", { name: "ポイントで見る" }).click();
  await expectScene(page, /^point:/);
  await expect(page).toHaveURL(new RegExp(`&shot=${before}`));
  expect(errors).toEqual([]);
});

test("a form is compared with another player, with the own misses and with one other own shot", async ({ page }) => {
  await atRest(page);
  await openAsFirstPlayer(page, "demo-003");
  await jump(page, "フォーム");
  const section = page.locator("#section-form");
  const targets = section.getByRole("radiogroup", { name: "比べる相手" });
  const shown = (of: "a" | "b") => section.locator(`[data-form-shown="${of}"]`);
  // The last player listed is one of the opponents; the partner, shown first, is chosen when the section opens.
  const opponent = (await targets.locator('[data-form-target^="player:"]').last().getAttribute("data-form-target"))!;
  for (const target of [opponent, "miss", "own"]) {
    await targets.locator(`[data-form-target="${target}"]`).click();
    await expect(targets.locator(`[data-form-target="${target}"]`)).toBeChecked();
    await expectScene(page, new RegExp(`^form:.*${target.replace(":", ".")}`));
    // Two different shots, one of each side of the comparison.
    const [a, b] = [await section.locator('[data-lane="a"]').first().getAttribute("data-shown-shot"), await section.locator('[data-lane="b"]').first().getAttribute("data-shown-shot")];
    expect(a).not.toBe(b);
  }
  await expect(shown("b")).toContainText("いちばん違う1本");
  await targets.locator('[data-form-target="miss"]').click();
  await expect(shown("a")).toContainText("成功");
  await expect(shown("b")).toContainText("ミス");
  const stroke = section.locator("[data-form-stroke]").nth(1);
  await stroke.click();
  await expect(stroke).toBeChecked();
  await expectScene(page, new RegExp(`${await stroke.getAttribute("data-form-stroke")}`));
});

test("a motion that cannot be read says why, and is read again on request", async ({ page }) => {
  const motions = "**/api/matches/*/points/*/motion*";
  const answer = async (status: number) => {
    await page.unroute(motions);
    await page.route(motions, (route) => route.fulfill({ status, body: "{}" }));
  };
  const say = async (status: number, text: string, button: string | null) => {
    await answer(status);
    await page.goto("/matches/demo-001?player=A1&point=demo-001-p5");
    await expect(stage(page).getByRole("status")).toContainText(text);
    await expect(replay(page)).toHaveCount(0);
    if (button === null) await expect(stage(page).getByRole("status").getByRole("button")).toHaveCount(0);
    else await expect(stage(page).getByRole("button", { name: button })).toBeVisible();
  };
  await say(404, "3Dの動きがありません。", null);
  await say(401, "ログインの有効期限が切れました。", "読み込み直す");
  await say(409, "集計が更新されました。", "読み込み直す");
  await say(503, "つながりません。", "もう一度");
  await say(500, "3Dの動きを読み込めませんでした。", "もう一度");
  await page.unroute(motions);
  await stage(page).getByRole("button", { name: "もう一度" }).click();
  await expect(replay(page)).toBeVisible();
  await expect(stage(page).getByRole("status")).toHaveCount(0);
});

test("the court and the figure do not wait for the motion of the point, which is said to be on its way", async ({ page }) => {
  await atRest(page);
  let arrive = () => {};
  const held = new Promise<void>((done) => { arrive = done; });
  await page.route("**/api/matches/*/points/*/motion*", async (route) => {
    await held;
    await route.continue();
  });
  const figure = page.waitForResponse("**/body/body.bin*");
  await page.goto("/matches/demo-001?player=A1&point=demo-001-p5");
  expect((await figure).ok()).toBe(true);
  await expect(stage(page).locator("canvas")).toBeVisible();
  await expect(stage(page).getByRole("status")).toHaveText("3Dの動きを読み込んでいます");
  await expect(replay(page)).toHaveCount(0);
  arrive();
  await expect(replay(page)).toBeVisible();
  await expect(stage(page).getByRole("status")).toHaveCount(0);
});

test("the court and the studio come back without building their shaders again", async ({ page }) => {
  await atRest(page);
  await page.addInitScript(() => {
    const { prototype } = WebGL2RenderingContext;
    const { linkProgram } = prototype;
    Object.assign(window, { shadersBuilt: 0 });
    prototype.linkProgram = function (program) {
      (window as unknown as { shadersBuilt: number }).shadersBuilt++;
      linkProgram.call(this, program);
    };
  });
  const built = () => page.evaluate(() => (window as unknown as { shadersBuilt: number }).shadersBuilt);
  await openAsFirstPlayer(page);
  // Each takes the place of the other as a whole: the ground, the lights and the figures.
  const thereAndBack = async () => {
    await jump(page, "サーブ");
    await expect(page.getByTestId("player-tag").first()).toBeVisible(MANY_FRAMES);
    await expectPicture(page);
    await jump(page, "フォーム");
    await expect(page.getByTestId("measure-a")).toBeVisible(MANY_FRAMES);
    await expectPicture(page);
  };
  await thereAndBack();
  const once = await built();
  expect(once).toBeGreaterThan(0);
  await thereAndBack();
  expect(await built()).toBe(once);
});

test("figures that cannot be read say so until they are read", async ({ page }) => {
  await atRest(page);
  const figures = "**/body/body.bin*";
  await page.route(figures, (route) => route.abort());
  await openAsFirstPlayer(page);
  const status = stage(page).getByRole("status");
  await expect(status).toContainText("選手の姿を読み込めませんでした。");
  // Trying again without a connection says the same; with one the figures come and the words go.
  await status.getByRole("button", { name: "もう一度" }).click();
  await expect(status).toContainText("選手の姿を読み込めませんでした。");
  await page.unroute(figures);
  await status.getByRole("button", { name: "もう一度" }).click();
  await expect(status).toHaveCount(0);
  await expectPicture(page);
});

test("a 3D part that does not arrive leaves the drawings, and is fetched again on request", async ({ page }) => {
  await atRest(page);
  let away = true;
  // The files are named by their contents, so the 3D library is known by its own words.
  await page.route("**/_next/static/chunks/*.js", async (route) => {
    const response = await route.fetch();
    if (away && (await response.text()).includes("THREE.WebGLRenderer")) await route.abort();
    else await route.fulfill({ response });
  });
  await page.goto("/matches/demo-001?player=A1&point=demo-001-p5");
  await expect(stage(page)).toHaveAttribute("data-stage-phase", "failed");
  await expect(stage(page).getByRole("status")).toContainText("3Dを表示できなかったため、図で示します。");
  await expect(stage(page).locator("[data-flat-shot]").first()).toBeAttached();
  away = false;
  await stage(page).getByRole("button", { name: "3Dをもう一度試す" }).click();
  await expect(replay(page)).toBeVisible();
  await expectPicture(page);
});

for (const [over, own] of [["the screen", true], ["the page, where the browser has no full screen for it", false]] as const) {
  test(`a shot played from a stage over ${over} does not hand the keyboard to the hidden panel`, async ({ page, isMobile }) => {
    await atRest(page);
    // An iPhone gives its screen to videos only.
    if (!own) await page.addInitScript(() => Object.defineProperty(Document.prototype, "fullscreenEnabled", { get: () => false }));
    await openAsFirstPlayer(page);
    await jump(page, "サーブ");
    await expectPicture(page);
    const before = await stage(page).boundingBox();
    await stage(page).getByRole("button", { name: "全画面で見る" }).click();
    await expect(stage(page).getByRole("button", { name: "全画面を終える" })).toBeVisible();
    await expect.poll(async () => (await stage(page).boundingBox())!.height).toBeGreaterThan(before!.height * 1.05);
    if (!own) {
      expect(await stage(page).boundingBox()).toEqual({ x: 0, y: 0, ...page.viewportSize()! });
      await expect(bar(page)).toHaveAttribute("inert");
    }
    await expectPicture(page);
    await pressServe(page, isMobile);
    await page.getByTestId("stage-callout").getByRole("button", { name: "再生" }).click();
    await expectScene(page, /^point:/);
    await expect(replay(page)).toBeVisible();
    // The panel's close button would take the space bar.
    await page.keyboard.press("Space");
    await page.waitForTimeout(300);
    await expectScene(page, /^point:/);
    if (own) await stage(page).getByRole("button", { name: "全画面を終える" }).click();
    else await page.keyboard.press("Escape");
    await expect(stage(page).getByRole("button", { name: "全画面で見る" })).toBeVisible();
    await expect(drawer(page).getByTestId("point-detail")).toBeVisible();
    await expect(bar(page)).not.toHaveAttribute("inert");
  });
}

test("with reduced motion nothing plays until it is asked to", async ({ page }) => {
  await page.emulateMedia({ reducedMotion: "reduce" });
  await openAsFirstPlayer(page, "demo-003");
  const slider = replay(page).getByRole("slider", { name: "再生位置" });
  await expect(slider).toBeVisible();
  const start = await seconds(slider);
  await page.waitForTimeout(700);
  expect(await seconds(slider)).toBe(start);
  await replay(page).getByRole("button", { name: "再生", exact: true }).click();
  await expect.poll(() => seconds(slider)).toBeGreaterThan(start);

  await jump(page, "フォーム");
  const swing = page.getByTestId("swing-controls");
  await expect(swing.getByRole("slider")).toHaveAttribute("aria-valuetext", "打点");
  await expect(swing.getByRole("button", { name: "スイングを再生" })).toBeVisible();
});

test("a stage whose 3D stopped goes on in 2D and can be started again", async ({ page }) => {
  await atRest(page);
  await openAsFirstPlayer(page);
  await expectPicture(page);
  await stage(page).locator("canvas").evaluate((canvas: HTMLCanvasElement) => canvas.getContext("webgl2")!.getExtension("WEBGL_lose_context")!.loseContext());
  await expect(stage(page)).toHaveAttribute("data-stage-phase", "lost");
  await expect(stage(page).getByRole("status")).toContainText("3Dの表示が止まったため、図で示します。");
  await expect(stage(page).locator("[data-flat-shot]").first()).toBeAttached();
  await stage(page).getByRole("button", { name: "3Dをもう一度試す" }).click();
  await expectPicture(page);
});

test("a window with no room beside the controls does not stop the 3D", async ({ page }) => {
  await atRest(page);
  await openAsFirstPlayer(page);
  await expectPicture(page);
  const { width, height } = page.viewportSize()!;
  const canvasWidth = () => stage(page).locator("canvas").evaluate((canvas) => canvas.clientWidth);
  const before = await canvasWidth();
  await page.setViewportSize({ width: 12, height: 480 });
  await expect.poll(canvasWidth).toBeLessThan(20);
  await page.setViewportSize({ width, height });
  await expect.poll(canvasWidth).toBe(before);
  await expectPicture(page);
});

test("on a phone the stage folds away for the text and opens again for a point", async ({ page, isMobile }) => {
  test.skip(!isMobile, "the stage stands beside the text at 1440px");
  await openAsFirstPlayer(page);
  const height = async () => (await stage(page).boundingBox())?.height ?? 0;
  expect(await height()).toBeGreaterThan(250);
  const slider = replay(page).locator("input");
  await expect.poll(() => seconds(slider)).toBeGreaterThan(0);
  await page.getByRole("button", { name: /^3D ?をたたむ$/ }).click();
  await expect.poll(height).toBeLessThan(2);
  const open = page.getByRole("button", { name: /^3D ?を開く$/ });
  await expect(open).toHaveAttribute("aria-expanded", "false");
  // Folded away it cannot be reached and stands still; what the reader goes on to is shown when it is back.
  await expect(stage(page)).toHaveAttribute("inert");
  const folded = await seconds(slider);
  await page.waitForTimeout(700);
  expect(await seconds(slider)).toBe(folded);
  await open.click();
  await expect(stage(page)).not.toHaveAttribute("inert");
  await expect.poll(() => seconds(slider)).toBeGreaterThan(folded);
  await page.getByRole("button", { name: /^3D ?をたたむ$/ }).click();
  await jump(page, "サーブ");
  await expectScene(page, /^opening:/);
  await open.click();
  await expectScene(page, /^serve:/);
  await page.getByRole("button", { name: /^3D ?をたたむ$/ }).click();
  await jump(page, "流れ");
  await page.locator("[data-point-dot]").first().click();
  await expect.poll(height).toBeGreaterThan(250);
  // The panel lies under the stage, so both can be used.
  const [panel, picture] = [(await drawer(page).boundingBox())!, (await stage(page).boundingBox())!];
  expect(panel.y).toBeGreaterThanOrEqual(picture.y + picture.height - 1);
  await replay(page).getByRole("button", { name: /^(止める|再生)$/ }).click();
});
