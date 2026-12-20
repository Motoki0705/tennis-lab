/**
 * Starts the prebuilt server (`npm run build:demo` first) with wrong data
 * sources and checks that it exits instead of serving prerendered pages.
 */
import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { existsSync } from "node:fs";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";

const root = path.dirname(path.dirname(fileURLToPath(import.meta.url)));
const nextBin = path.join(root, "node_modules", ".bin", "next");

function start(source: string | undefined, mode: string | undefined, port: number): Promise<{ code: number | null; output: string }> {
  const env = { ...process.env };
  delete env.TENNIS_WEB_DATA_SOURCE;
  delete env.TENNIS_WEB_AUTH_MODE;
  if (source !== undefined) env.TENNIS_WEB_DATA_SOURCE = source;
  if (mode !== undefined) env.TENNIS_WEB_AUTH_MODE = mode;
  return new Promise((resolve, reject) => {
    const child = spawn(nextBin, ["start", "-p", String(port)], { cwd: root, env });
    let output = "";
    child.stdout.on("data", (d) => (output += d));
    child.stderr.on("data", (d) => (output += d));
    const timer = setTimeout(() => {
      child.kill("SIGKILL");
      reject(new Error(`server kept running with TENNIS_WEB_DATA_SOURCE=${source}:\n${output}`));
    }, 30_000);
    child.on("exit", (code) => {
      clearTimeout(timer);
      resolve({ code, output });
    });
  });
}

test("a prebuilt server refuses to start with a wrong data source", async (t) => {
  assert.ok(existsSync(path.join(root, ".next", "BUILD_ID")), "run `npm run build:demo` before this test");
  const cases: [string | undefined, string | undefined, RegExp][] = [
    [undefined, "open-demo", /got unset/],
    ["bogus", "open-demo", /got "bogus"/],
    ["api", "required", /build used "demo"/],
    ["demo", undefined, /TENNIS_WEB_AUTH_MODE must be/],
    ["demo", "required", /build used "open-demo"/],
  ];
  // Override when another checkout's tests hold the ports.
  let port = Number(process.env.STARTUP_TEST_PORT ?? 3640);
  for (const [source, mode, message] of cases) {
    await t.test(`source=${source ?? "(unset)"} mode=${mode ?? "(unset)"}`, async () => {
      const { code, output } = await start(source, mode, port++);
      assert.equal(code, 1, output);
      assert.match(output, message);
    });
  }
});
