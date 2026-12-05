import { defineConfig } from "@playwright/test";

const port = 3539;

export default defineConfig({
  testDir: "./tests/browser",
  outputDir: "./test-results",
  workers: 1,
  timeout: 60_000,
  use: { baseURL: `http://127.0.0.1:${port}`, browserName: "chromium", locale: "ja-JP" },
  projects: [
    { name: "pc", use: { viewport: { width: 1440, height: 900 } } },
    { name: "sp", use: { viewport: { width: 390, height: 844 }, deviceScaleFactor: 2, isMobile: true, hasTouch: true } },
  ],
  webServer: {
    // Serves the existing `npm run build:demo` output.
    command: `npm run start:demo -- --hostname 127.0.0.1 --port ${port}`,
    url: `http://127.0.0.1:${port}/matches`,
    timeout: 60_000,
    reuseExistingServer: false,
  },
});
