import { defineConfig } from "@playwright/test";

// Override when another checkout's tests hold the ports.
const port = Number(process.env.PLAYWRIGHT_PORT ?? 3539);
/** The development server (`next dev`, React Strict Mode) for `*.dev.spec.ts`. */
const devPort = Number(process.env.PLAYWRIGHT_DEV_PORT ?? 3540);

export default defineConfig({
  testDir: "./tests/browser",
  outputDir: "./test-results",
  workers: 1,
  timeout: 60_000,
  use: {
    baseURL: `http://127.0.0.1:${port}`,
    browserName: "chromium",
    locale: "ja-JP",
    // The 3D parts need WebGL; CI has no GPU, so Chromium draws with SwiftShader (software).
    launchOptions: { args: ["--use-angle=swiftshader", "--enable-unsafe-swiftshader"] },
  },
  projects: [
    { name: "pc", testIgnore: /\.dev\.spec\.ts$/, use: { viewport: { width: 1440, height: 900 } } },
    { name: "sp", testIgnore: /\.dev\.spec\.ts$/, use: { viewport: { width: 390, height: 844 }, deviceScaleFactor: 2, isMobile: true, hasTouch: true } },
    { name: "dev", testMatch: /\.dev\.spec\.ts$/, use: { baseURL: `http://127.0.0.1:${devPort}`, viewport: { width: 1440, height: 900 } } },
  ],
  webServer: [
    {
      // Serves the existing `npm run build:demo` output.
      command: `npm run start:demo -- --hostname 127.0.0.1 --port ${port}`,
      url: `http://127.0.0.1:${port}/matches`,
      timeout: 60_000,
      reuseExistingServer: false,
    },
    {
      // Writes to .next/dev, so the production build above is left as it is.
      command: `npm run dev:demo -- --hostname 127.0.0.1 --port ${devPort}`,
      url: `http://127.0.0.1:${devPort}/matches`,
      timeout: 120_000,
      reuseExistingServer: false,
    },
  ],
});
