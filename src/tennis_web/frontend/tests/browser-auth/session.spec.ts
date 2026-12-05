import { execFileSync } from "node:child_process";
import { randomUUID } from "node:crypto";
import { resolve } from "node:path";
import { expect, test, type Page } from "@playwright/test";
import { encode } from "next-auth/jwt";

import { signServerToken, type ServerIdentity } from "../../src/lib/auth/token";

const apiOrigin = process.env.TENNIS_WEB_API_ORIGIN!;
const uiOrigin = process.env.AUTH_URL!;
const matchId = process.env.TENNIS_WEB_BROWSER_MATCH_ID!;
const repo = process.env.TENNIS_WEB_BROWSER_REPO!;
const cookieName = "authjs.session-token";
const matchUrl = `/matches/m-${matchId}`;

function admin(...args: string[]) {
  execFileSync(resolve(repo, ".venv/bin/python"), [
    "-c",
    "import os, sys; from src.tennis_web.backend.admin.__main__ import main; " +
      "raise SystemExit(main(sys.argv[1:], url=os.environ['TENNIS_WEB_BROWSER_DATABASE_URL'], " +
      "schema=os.environ['TENNIS_WEB_BROWSER_SCHEMA']))",
    ...args,
  ], { cwd: repo });
}

function authorization(identity: ServerIdentity) {
  return { Authorization: `Bearer ${signServerToken(identity, process.env.TENNIS_WEB_API_SECRET!)}` };
}

async function requestAccess(page: Page) {
  const sub = `browser-${randomUUID()}`;
  const started = await page.request.post(`${apiOrigin}/v0/sessions`, {
    headers: authorization({ aud: "tennis-web-google-login", sub }),
  });
  expect(started.status()).toBe(201);
  const { id: sid } = await started.json() as { id: string };
  const google = { sub, sid, email: `${sub}@example.test`, name: "Browser Fixture" };
  const cookie = {
    name: cookieName,
    value: await encode({ token: { google }, salt: cookieName, secret: process.env.AUTH_SECRET! }),
    url: uiOrigin,
    httpOnly: true,
    sameSite: "Lax" as const,
  };
  await page.context().addCookies([cookie]);
  await page.goto("/matches");
  await expect(page.getByRole("heading", { name: "アクセス申請" })).toBeVisible();
  const signedGoogle = { aud: "tennis-web-google", ...google } as const;
  await page.getByRole("button", { name: "アクセスを申請" }).click();
  await expect(page.getByRole("heading", { name: "承認待ち" })).toBeVisible();
  const pending = await page.request.get(`${apiOrigin}/v0/account`, { headers: authorization(signedGoogle) });
  expect(pending.status()).toBe(200);
  const { id } = await pending.json() as { id: string };
  admin("grant-match", id, matchId);
  admin("approve", id, "--by", "browser-fixture");
  return { id, sid, cookie };
}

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
  await expect(page.getByRole("link", { name: "コート分析", exact: true })).toBeVisible();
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
  // V6 has no day played, so the match sits under the undated group with the day it was added.
  await expect(sidebar.getByRole("heading", { name: "日付不明" })).toBeVisible();
  await expect(sidebar.locator(`a[href="${matchUrl}"]`)).toContainText(/\d{4}年\d{1,2}月\d{1,2}日に追加$/);
  await sidebar.locator(`a[href="${matchUrl}"]`).click();
  await expect(page).toHaveURL(new RegExp(`${matchUrl}$`));
  await expect(sidebar.locator(`a[href="${matchUrl}"]`)).toHaveAttribute("aria-current", "page");
  await expect(page.getByText("Browser Fixture", { exact: true })).toBeVisible();
  await page.getByRole("button", { name: "ログアウト" }).click();
  await expect(page).toHaveURL(/\/login$/);
  expect((await page.context().cookies()).find(({ name }) => name === cookieName)).toBeUndefined();
  expect((await page.request.get(`${apiOrigin}/v0/matches/m-${matchId}`, { headers: signedApi })).status()).toBe(401);
});

test("back and forward with cached route data hide the match after CLI stop", async ({ page }) => {
  const { id } = await requestAccess(page);
  await page.goto("/matches");
  await page.locator(`a[href="${matchUrl}"]`).first().click();
  const court = page.getByRole("link", { name: "コート分析", exact: true });
  await court.click();
  await expect(page.getByRole("heading", { name: "コートで見る配球" })).toBeVisible();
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
  await expect(page.getByRole("link", { name: "コート分析", exact: true })).toBeVisible();
  await page.goto("/access");
  await expect(page.getByRole("heading", { name: "承認済み" })).toBeVisible();
  admin("stop", id, "--by", "browser-fixture");

  await page.goBack({ waitUntil: "commit" });
  await expect(page).toHaveURL(/\/access$/);
  await expect(page.getByRole("heading", { name: "再ログインしてください" })).toBeVisible();
  expect(await page.evaluate(() => sessionStorage.getItem("restored-match-display")), skipped.join(", ")).toBe("none");
  await expect(page.locator("[data-protected-match]")).toHaveCount(0);
});
