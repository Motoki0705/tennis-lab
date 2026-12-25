import { defineConfig } from "@playwright/test";

import { API_ORIGIN, inviteOnlyAppServers, PROXY_CONTROL, PROXY_ORIGIN, UI_ORIGIN } from "./tests/browser-auth/app-servers";

const webServer = [
  ...inviteOnlyAppServers(PROXY_ORIGIN),
  {
    command: "node tests/browser-auth/backend-proxy.mjs",
    url: PROXY_CONTROL,
    env: { API_ORIGIN, PROXY_ORIGIN, PROXY_CONTROL },
  },
];

export default defineConfig({
  testDir: "./tests/browser-auth",
  outputDir: "./test-results/auth",
  workers: 1,
  // Each access is granted by a Python process, and the CPU draws the 3D stage: slow on a busy computer.
  timeout: 240_000,
  expect: { timeout: 30_000 },
  use: {
    baseURL: UI_ORIGIN,
    browserName: "chromium",
    channel: "chromium",
    // The 3D stage rests, so that the CPU that draws it is free for what these tests check.
    contextOptions: { reducedMotion: "reduce" },
    launchOptions: {
      ignoreDefaultArgs: ["--disable-back-forward-cache"],
      args: [
        // The 3D stage needs WebGL; without a GPU Chromium draws with SwiftShader (software).
        "--use-angle=swiftshader", "--enable-unsafe-swiftshader",
        // Exercise a snapshot restoration even for pages that use no-store.
        "--enable-features=BackForwardCache:should_ignore_blocklists/true,CacheControlNoStoreEnterBackForwardCache:level/restore-unless-cookie-change",
      ],
    },
  },
  webServer,
});
