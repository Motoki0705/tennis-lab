import { defineConfig } from "@playwright/test";

const port = 3249;

export default defineConfig({
  testDir: "./tests/browser",
  outputDir: "./test-results",
  workers: 1,
  timeout: 60_000,
  use: {
    baseURL: `http://127.0.0.1:${port}`,
    browserName: "chromium",
    locale: "ja-JP",
    // CI has no GPU; WebGL runs on SwiftShader.
    launchOptions: { args: ["--use-angle=swiftshader", "--enable-unsafe-swiftshader"] },
  },
  projects: [
    { name: "pc", use: { viewport: { width: 1440, height: 900 } } },
    { name: "sp", use: { viewport: { width: 390, height: 844 }, deviceScaleFactor: 2, isMobile: true, hasTouch: true } },
  ],
  webServer: {
    // Serves the existing `npm run build` output (out/).
    command: `node scripts/serve-static.mjs out ${port}`,
    url: `http://127.0.0.1:${port}/`,
    timeout: 30_000,
    reuseExistingServer: false,
  },
});
