import { defineConfig } from "@playwright/test";

// Override when another checkout's tests hold the port.
const port = Number(process.env.PLAYWRIGHT_PORT ?? 3539);

export default defineConfig({
  testDir: "./tests/browser",
  outputDir: "./test-results",
  workers: 1,
  // The CPU draws the 3D stage here, so what it shows arrives late: a test that hangs fails at a single step, not at the total.
  timeout: 240_000,
  expect: { timeout: 30_000 },
  use: {
    baseURL: `http://127.0.0.1:${port}`,
    browserName: "chromium",
    locale: "ja-JP",
    // The 3D stage needs WebGL; CI has no GPU, so Chromium draws with SwiftShader (software).
    launchOptions: { args: ["--use-angle=swiftshader", "--enable-unsafe-swiftshader"] },
  },
  projects: [
    { name: "pc", use: { viewport: { width: 1440, height: 900 } } },
    // What an iPhone shows of a page between the bars of Safari.
    { name: "sp", use: { viewport: { width: 390, height: 664 }, deviceScaleFactor: 2, isMobile: true, hasTouch: true } },
  ],
  webServer: {
    // Serves the existing `npm run build:demo` output.
    command: `npm run start:demo -- --hostname 127.0.0.1 --port ${port}`,
    url: `http://127.0.0.1:${port}/matches`,
    timeout: 60_000,
    reuseExistingServer: false,
  },
});
