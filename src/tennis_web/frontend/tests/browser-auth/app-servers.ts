// The app as the invite-only browser tests run it: the API on a disposable Web schema of the
// local tennis_web_dev database, and `npm run start` built with TENNIS_WEB_DATA_SOURCE=api and
// TENNIS_WEB_AUTH_MODE=required. Free of Playwright imports so another app's Playwright config
// (the public site's link check) can start the same servers.
import { randomBytes, randomUUID } from "node:crypto";
import { resolve } from "node:path";

export const UI_ORIGIN = "http://127.0.0.1:3540";
export const API_ORIGIN = "http://127.0.0.1:3541";
export const PROXY_ORIGIN = "http://127.0.0.1:3542";
export const PROXY_CONTROL = "http://127.0.0.1:3543";
const FRONTEND = resolve(__dirname, "../..");
const REPO = resolve(FRONTEND, "../../..");

/**
 * Reads the fixture database settings, fixes the shared secrets in process.env (so the test
 * workers sign with the same values as the servers) and returns the two web servers.
 */
export function inviteOnlyAppServers(backendOrigin = API_ORIGIN) {
  const database = process.env.TENNIS_WEB_BROWSER_DATABASE_URL;
  const matchId = process.env.TENNIS_WEB_BROWSER_MATCH_ID;
  if (!database || !matchId || !/^[1-9][0-9]*$/.test(matchId)) {
    throw new Error("Set TENNIS_WEB_BROWSER_DATABASE_URL and TENNIS_WEB_BROWSER_MATCH_ID for the local Web fixture.");
  }
  const env = {
    TENNIS_WEB_DATA_SOURCE: "api",
    TENNIS_WEB_AUTH_MODE: "required",
    AUTH_URL: UI_ORIGIN,
    AUTH_GOOGLE_ID: "browser-fixture",
    AUTH_GOOGLE_SECRET: "browser-fixture",
    AUTH_SECRET: process.env.TENNIS_WEB_BROWSER_AUTH_SECRET ?? randomBytes(32).toString("hex"),
    TENNIS_WEB_API_ORIGIN: backendOrigin,
    TENNIS_WEB_API_SECRET: process.env.TENNIS_WEB_BROWSER_API_SECRET ?? randomBytes(32).toString("hex"),
    TENNIS_WEB_BROWSER_SCHEMA: process.env.TENNIS_WEB_BROWSER_SCHEMA ?? `tennis_web_browser_${randomUUID().replaceAll("-", "")}`,
    TENNIS_WEB_BROWSER_DATABASE_URL: database,
    TENNIS_WEB_BROWSER_MATCH_ID: matchId,
    TENNIS_WEB_BROWSER_API_ORIGIN: API_ORIGIN,
    TENNIS_WEB_BROWSER_REPO: REPO,
  };
  Object.assign(process.env, env, {
    TENNIS_WEB_BROWSER_AUTH_SECRET: env.AUTH_SECRET,
    TENNIS_WEB_BROWSER_API_SECRET: env.TENNIS_WEB_API_SECRET,
  });
  return [
    {
      command: ".venv/bin/python -m scripts.tennis_web.browser_auth_fixture",
      cwd: REPO,
      url: `${API_ORIGIN}/healthz`,
      env: {
        ...env,
        ...(process.env.TENNIS_WEB_BROWSER_MEDIA_ROOT ? {
          TENNIS_WEB_MEDIA_ROOT: process.env.TENNIS_WEB_BROWSER_MEDIA_ROOT,
          TENNIS_WEB_MEDIA_ORIGIN: API_ORIGIN,
          TENNIS_WEB_MEDIA_SECRET: randomBytes(32).toString("hex"),
        } : {}),
      },
      gracefulShutdown: { signal: "SIGTERM" as const, timeout: 5000 },
    },
    {
      command: "npm run start -- --hostname 127.0.0.1 --port 3540",
      cwd: FRONTEND,
      url: `${UI_ORIGIN}/login`,
      env,
      gracefulShutdown: { signal: "SIGTERM" as const, timeout: 5000 },
    },
  ];
}
