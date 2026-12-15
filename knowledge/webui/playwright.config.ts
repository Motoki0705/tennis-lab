import { defineConfig } from "@playwright/test";
import path from "node:path";
import { citationFixtureRoot } from "./tests/citation-fixture";
import { readingFixtureRoot } from "./tests/reading-fixture";
export default defineConfig({
  testDir: "./tests/browser",
  workers: 1,
  timeout: 60000,
  use: {
    baseURL: "http://127.0.0.1:3137",
    browserName: "chromium",
    viewport: { width: 1440, height: 1000 },
    // The screenshots in assets/ use the dark theme; tests that need the light one emulate it.
    colorScheme: "dark",
  },
  projects: [
    {
      name: "reading",
      testMatch: "papers.spec.ts",
      use: { baseURL: "http://127.0.0.1:3139" },
    },
    {
      name: "library",
      testMatch: ["library.spec.ts", "navigation.spec.ts", "filters.spec.ts", "wasb.spec.ts", "paper-search.spec.ts"],
    },
    {
      name: "citations",
      testMatch: "citations.spec.ts",
      use: { baseURL: "http://127.0.0.1:3138" },
    },
  ],
  webServer: [
    {
      command:
        "KNOWLEDGE_NEXT_DIST=.next-e2e npm run dev -- --hostname 127.0.0.1 --port 3137",
      url: "http://127.0.0.1:3137",
      timeout: 120000,
      reuseExistingServer: false,
    },
    {
      command:
        "npx tsx tests/citation-fixture.ts && npm run dev -- --hostname 127.0.0.1 --port 3138",
      env: {
        KNOWLEDGE_DIR: citationFixtureRoot,
        KNOWLEDGE_NEXT_DIST: ".next-e2e-citations",
      },
      url: "http://127.0.0.1:3138",
      timeout: 120000,
      reuseExistingServer: false,
    },
    {
      command:
        "npx tsx tests/reading-fixture.ts && npm run dev -- --hostname 127.0.0.1 --port 3139",
      env: {
        KNOWLEDGE_DIR: readingFixtureRoot,
        KNOWLEDGE_NODES_DIR: path.join(readingFixtureRoot, "nodes", "ball_detection"),
        KNOWLEDGE_NEXT_DIST: ".next-e2e-reading",
      },
      url: "http://127.0.0.1:3139",
      timeout: 120000,
      reuseExistingServer: false,
    },
  ],
});
