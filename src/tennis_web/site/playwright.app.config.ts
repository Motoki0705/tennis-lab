// Follows the top-right link into the real app, started by the app's own invite-only browser
// test servers (../frontend/tests/browser-auth/app-servers.ts): the API on a disposable Web
// schema and `npm run start` built with TENNIS_WEB_DATA_SOURCE=api and TENNIS_WEB_AUTH_MODE=required.
// Prerequisites and the run command: README.md#アプリへのリンク.
import { defineConfig } from "@playwright/test";

import { inviteOnlyAppServers, UI_ORIGIN } from "../frontend/tests/browser-auth/app-servers";
import { parseAppUrl } from "./src/lib/app-url";

if (new URL(parseAppUrl(process.env.NEXT_PUBLIC_TENNIS_WEB_APP_URL)).origin !== UI_ORIGIN) {
  throw new Error(`Build and run the site with NEXT_PUBLIC_TENNIS_WEB_APP_URL on ${UI_ORIGIN} for this check.`);
}

const port = 3250;

export default defineConfig({
  testDir: "./tests/browser-app",
  outputDir: "./test-results/app",
  workers: 1,
  timeout: 60_000,
  use: {
    baseURL: `http://127.0.0.1:${port}`,
    browserName: "chromium",
    locale: "ja-JP",
    launchOptions: { args: ["--use-angle=swiftshader", "--enable-unsafe-swiftshader"] },
  },
  projects: [
    { name: "pc", use: { viewport: { width: 1440, height: 900 } } },
    { name: "sp", use: { viewport: { width: 390, height: 844 }, deviceScaleFactor: 2, isMobile: true, hasTouch: true } },
  ],
  webServer: [
    ...inviteOnlyAppServers(),
    {
      command: `node scripts/serve-static.mjs out ${port}`,
      url: `http://127.0.0.1:${port}/`,
      timeout: 30_000,
      reuseExistingServer: false,
    },
  ],
});
