import { randomBytes, randomUUID } from "node:crypto";
import { resolve } from "node:path";
import { defineConfig } from "@playwright/test";

const database = process.env.TENNIS_WEB_BROWSER_DATABASE_URL;
const matchId = process.env.TENNIS_WEB_BROWSER_MATCH_ID;
if (!database || !matchId || !/^[1-9][0-9]*$/.test(matchId)) {
  throw new Error("Set TENNIS_WEB_BROWSER_DATABASE_URL and TENNIS_WEB_BROWSER_MATCH_ID for the local Web fixture.");
}

const repo = resolve(__dirname, "../../..");
const uiOrigin = "http://127.0.0.1:3540";
const apiOrigin = "http://127.0.0.1:3541";
const env = {
  TENNIS_WEB_DATA_SOURCE: "api",
  TENNIS_WEB_AUTH_MODE: "required",
  AUTH_URL: uiOrigin,
  AUTH_GOOGLE_ID: "browser-fixture",
  AUTH_GOOGLE_SECRET: "browser-fixture",
  AUTH_SECRET: process.env.TENNIS_WEB_BROWSER_AUTH_SECRET ?? randomBytes(32).toString("hex"),
  TENNIS_WEB_API_ORIGIN: apiOrigin,
  TENNIS_WEB_API_SECRET: process.env.TENNIS_WEB_BROWSER_API_SECRET ?? randomBytes(32).toString("hex"),
  TENNIS_WEB_BROWSER_SCHEMA: process.env.TENNIS_WEB_BROWSER_SCHEMA ?? `tennis_web_browser_${randomUUID().replaceAll("-", "")}`,
  TENNIS_WEB_BROWSER_DATABASE_URL: database,
  TENNIS_WEB_BROWSER_MATCH_ID: matchId,
  TENNIS_WEB_BROWSER_REPO: repo,
};
Object.assign(process.env, env, {
  TENNIS_WEB_BROWSER_AUTH_SECRET: env.AUTH_SECRET,
  TENNIS_WEB_BROWSER_API_SECRET: env.TENNIS_WEB_API_SECRET,
});

export default defineConfig({
  testDir: "./tests/browser-auth",
  outputDir: "./test-results/auth",
  workers: 1,
  timeout: 30_000,
  use: {
    baseURL: uiOrigin,
    browserName: "chromium",
    channel: "chromium",
    launchOptions: {
      ignoreDefaultArgs: ["--disable-back-forward-cache"],
      args: [
        // Exercise a snapshot restoration even for pages that use no-store.
        "--enable-features=BackForwardCache:should_ignore_blocklists/true,CacheControlNoStoreEnterBackForwardCache:level/restore-unless-cookie-change",
      ],
    },
  },
  webServer: [
    {
      command: ".venv/bin/python -m scripts.tennis_web.browser_auth_fixture",
      cwd: repo,
      url: `${apiOrigin}/healthz`,
      env,
      gracefulShutdown: { signal: "SIGTERM", timeout: 5000 },
    },
    {
      command: "npm run start -- --hostname 127.0.0.1 --port 3540",
      url: `${uiOrigin}/login`,
      env,
      gracefulShutdown: { signal: "SIGTERM", timeout: 5000 },
    },
  ],
});
