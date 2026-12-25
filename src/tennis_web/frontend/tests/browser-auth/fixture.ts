import { execFileSync } from "node:child_process";
import { randomUUID } from "node:crypto";
import { resolve } from "node:path";
import { expect, type Page } from "@playwright/test";
import { encode } from "next-auth/jwt";

import { signServerToken, type ServerIdentity } from "../../src/lib/auth/token";

/** Shared steps of the invite-only browser tests against the disposable Web schema. */
export const apiOrigin = process.env.TENNIS_WEB_BROWSER_API_ORIGIN!;
export const uiOrigin = process.env.AUTH_URL!;
export const matchId = process.env.TENNIS_WEB_BROWSER_MATCH_ID!;
const repo = process.env.TENNIS_WEB_BROWSER_REPO!;
export const cookieName = "authjs.session-token";
export const matchUrl = `/matches/m-${matchId}`;

export function admin(...args: string[]) {
  adminCommands([args]);
}

export function adminCommands(commands: string[][]) {
  execFileSync(resolve(repo, ".venv/bin/python"), [
    "-c",
    "import json, os, sys\nfrom src.tennis_web.backend.admin.__main__ import main\n" +
      "for args in json.load(sys.stdin):\n" +
      "    exit_code = main(args, url=os.environ['TENNIS_WEB_BROWSER_DATABASE_URL'], schema=os.environ['TENNIS_WEB_BROWSER_SCHEMA'])\n" +
      "    if exit_code: raise SystemExit(exit_code)",
  ], { cwd: repo, input: JSON.stringify(commands) });
}

export function authorization(identity: ServerIdentity) {
  return { Authorization: `Bearer ${signServerToken(identity, process.env.TENNIS_WEB_API_SECRET!)}` };
}

/** Signs in with a fresh Google identity that has not requested access. */
export async function signIn(page: Page) {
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
  return { google, sid, cookie };
}

/** A match page keeps the sidebar behind the menu of its bar. */
export async function openMenu(page: Page) {
  await page.getByRole("button", { name: "メニューを開く" }).click();
  await expect(page.getByRole("navigation", { name: "サイドバー" })).toBeVisible();
}

/** Signs in, requests access and has the CLI approve it for the match. */
export async function requestAccess(page: Page) {
  const { google, sid, cookie } = await signIn(page);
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
