import { defineConfig } from "@playwright/test";

import { inviteOnlyAppServers, UI_ORIGIN } from "./tests/browser-auth/app-servers";

const webServer = inviteOnlyAppServers();

export default defineConfig({
  testDir: "./tests/browser-auth",
  outputDir: "./test-results/auth",
  workers: 1,
  timeout: 30_000,
  use: {
    baseURL: UI_ORIGIN,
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
  webServer,
});
