import { expect, test, type Page } from "@playwright/test";

import { PROXY_CONTROL } from "./app-servers";
import { admin, apiOrigin, authorization, cookieName, matchId, matchUrl, openMenu, requestAccess, signIn } from "./fixture";

test("logged out sessions cannot load pages or use already signed API requests", async ({ page }) => {
  await page.goto(matchUrl);
  await expect(page).toHaveURL(/\/login$/);
  const { id, sid, cookie } = await requestAccess(page);
  const signedApi = authorization({ aud: "tennis-web-api", sub: id, sid });
  const readMatch = () => page.request.get(`${apiOrigin}/v0/matches/m-${matchId}`, { headers: signedApi });
  expect((await readMatch()).status()).toBe(200);
  const response = await page.goto(matchUrl);
  expect(response?.headers()["cache-control"]).toMatch(/\bno-store\b/);
  const flight = await page.request.get(matchUrl, { headers: { RSC: "1" } });
  expect(flight.headers()["cache-control"]).toMatch(/\bno-store\b/);
  await expect(page.getByTestId("data-notes")).toBeVisible();
  expect((await page.request.get("/api/access/check")).status()).toBe(204);
  await page.goto("/access");
  await page.getByRole("button", { name: "ログアウト" }).click();
  await expect(page).toHaveURL(/\/login$/);
  expect((await page.context().cookies()).find(({ name }) => name === cookieName)).toBeUndefined();

  await page.context().addCookies([cookie]);
  const matchRequestCount = async () => (await page.request.get(`${apiOrigin}/browser-fixture/match-requests`)).json();
  const before = await matchRequestCount();
  expect((await page.request.get("/api/access/check")).status()).toBe(403);
  await page.goto(matchUrl);
  await expect(page).toHaveURL(/\/access$/);
  await expect(page.getByRole("heading", { name: "再ログインしてください" })).toBeVisible();
  await expect(page.locator("[data-protected-match]")).toHaveCount(0);
  expect(await matchRequestCount()).toBe(before);
  expect((await readMatch()).status()).toBe(401);
});

test("the sidebar lists the approved match, shows the account and logs out", async ({ page }) => {
  const { id, sid } = await requestAccess(page);
  const signedApi = authorization({ aud: "tennis-web-api", sub: id, sid });
  await page.goto("/matches");
  await expect(page.getByRole("heading", { name: "試合を選んでください" })).toBeVisible();
  const sidebar = page.getByRole("navigation", { name: "サイドバー" });
  // The fixture match has no day played, so the match sits under the undated group with the day it was added.
  await expect(sidebar.getByRole("heading", { name: "日付不明" })).toBeVisible();
  await expect(sidebar.locator(`a[href="${matchUrl}"]`)).toContainText(/\d{4}年\d{1,2}月\d{1,2}日に追加$/);
  await sidebar.locator(`a[href="${matchUrl}"]`).click();
  await expect(page).toHaveURL(new RegExp(`${matchUrl}$`));
  await openMenu(page);
  await expect(sidebar.locator(`a[href="${matchUrl}"]`)).toHaveAttribute("aria-current", "page");
  await expect(page.getByText("Browser Fixture", { exact: true })).toBeVisible();
  await page.getByRole("button", { name: "ログアウト" }).click();
  await expect(page).toHaveURL(/\/login$/);
  expect((await page.context().cookies()).find(({ name }) => name === cookieName)).toBeUndefined();
  expect((await page.request.get(`${apiOrigin}/v0/matches/m-${matchId}`, { headers: signedApi })).status()).toBe(401);
});

/** Runs `body` while the API refuses connections. */
async function whileOffline(page: Page, body: () => Promise<void>) {
  expect((await page.request.post(`${PROXY_CONTROL}/stop`)).status()).toBe(204);
  try {
    await body();
  } finally {
    expect((await page.request.post(`${PROXY_CONTROL}/start`)).status()).toBe(204);
  }
}

test("logging out while the API is offline says it is not confirmed, and works once it is back", async ({ page }) => {
  await requestAccess(page);
  const loggedIn = async () => (await page.context().cookies()).some(({ name }) => name === cookieName);
  // From the sidebar of the match pages, and from the access page.
  for (const [path, title] of [["/matches", "試合を選んでください"], ["/access", "承認済み"]] as const) {
    await page.goto(path);
    await expect(page.getByRole("heading", { name: title })).toBeVisible();
    await whileOffline(page, async () => {
      await page.getByRole("button", { name: "ログアウト" }).click();
      await expect(page.getByText("ログアウトを確認できませんでした", { exact: false })).toBeVisible();
      await expect(page.getByRole("heading", { name: title })).toBeVisible();
      expect(await loggedIn()).toBe(true);
    });
  }
  await page.getByRole("button", { name: "ログアウト" }).click();
  await expect(page).toHaveURL(/\/login$/);
  expect(await loggedIn()).toBe(false);
});

test("a request for access while the API is offline says it is not confirmed, and can be sent again", async ({ page }) => {
  await signIn(page);
  await page.goto("/access");
  const send = page.getByRole("button", { name: "アクセスを申請" });
  await whileOffline(page, async () => {
    await send.click();
    await expect(page.getByText("申請が届いたか確認できませんでした", { exact: false })).toBeVisible();
  });
  await send.click();
  await expect(page.getByRole("heading", { name: "承認待ち" })).toBeVisible();
});

test("back and forward with cached route data hide the match after CLI stop", async ({ page }) => {
  const { id } = await requestAccess(page);
  await page.goto("/matches");
  await page.locator(`a[href="${matchUrl}"]`).first().click();
  await expect(page.getByTestId("data-notes")).toBeVisible();
  // Choosing a player replaces the history entry, so Back still leaves the match.
  const chooser = page.getByRole("region", { name: "誰の振り返りをしますか？" });
  if (await chooser.count()) await chooser.getByRole("button").first().click();
  await expect(page).toHaveURL(/[?&]player=/);
  admin("stop", id, "--by", "browser-fixture");

  const release = Promise.withResolvers<void>();
  await page.route("**/api/access/check", async (route) => {
    await release.promise;
    await route.continue();
  });
  try {
    const checking = page.waitForRequest("**/api/access/check");
    await page.goBack();
    await checking;
    await expect(page.locator("html")).toHaveAttribute("data-match-history-check", "");
    await expect(page.locator("body")).toBeHidden();
  } finally {
    release.resolve();
  }
  await expect(page).toHaveURL(/\/access$/);
  await expect(page.getByRole("heading", { name: "再ログインしてください" })).toBeVisible();
  await page.goForward();
  await expect(page).toHaveURL(/\/access$/);
  await expect(page.locator("[data-protected-match]")).toHaveCount(0);
});

test("the browser cache keeps its restored document hidden after CLI stop", async ({ page }) => {
  const cdp = await page.context().newCDPSession(page);
  const skipped: string[] = [];
  cdp.on("Page.backForwardCacheNotUsed", ({ notRestoredExplanations }) => {
    skipped.push(...notRestoredExplanations.map(({ reason }) => reason));
  });
  await cdp.send("Page.enable");
  await page.addInitScript(() => {
    window.addEventListener("pageshow", (event) => {
      if (event.persisted && window.location.pathname.startsWith("/matches")) {
        sessionStorage.setItem("restored-match-display", getComputedStyle(document.body).display);
      }
    }, true);
  });
  const { id } = await requestAccess(page);
  await page.goto(matchUrl);
  await expect(page.getByTestId("data-notes")).toBeVisible();
  await page.goto("/access");
  await expect(page.getByRole("heading", { name: "承認済み" })).toBeVisible();
  admin("stop", id, "--by", "browser-fixture");

  await page.goBack({ waitUntil: "commit" });
  await expect(page).toHaveURL(/\/access$/);
  await expect(page.getByRole("heading", { name: "再ログインしてください" })).toBeVisible();
  expect(await page.evaluate(() => sessionStorage.getItem("restored-match-display")), skipped.join(", ")).toBe("none");
  await expect(page.locator("[data-protected-match]")).toHaveCount(0);
});
