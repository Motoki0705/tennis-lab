import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { constants, cpSync, mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";

test("the site refuses to build without the Tennis Web app URL", (t) => {
  // Next also loads .env.local. Build a clean copy without touching the developer's export.
  const root = join(import.meta.dirname, "..");
  const cwd = mkdtempSync(join(tmpdir(), "tennis-web-missing-url-"));
  t.after(() => rmSync(cwd, { recursive: true, force: true }));
  for (const name of ["src", "public", "next.config.ts", "tsconfig.json", "package.json", "package-lock.json", "node_modules"]) {
    cpSync(join(root, name), join(cwd, name), {
      recursive: true,
      mode: constants.COPYFILE_FICLONE,
      verbatimSymlinks: true,
    });
  }
  const env = { ...process.env, NEXT_TELEMETRY_DISABLED: "1" };
  delete env.NEXT_PUBLIC_TENNIS_WEB_APP_URL;
  const result = spawnSync(process.execPath, ["node_modules/next/dist/bin/next", "build"], {
    cwd, env, encoding: "utf8", timeout: 180_000,
  });
  assert.ifError(result.error);
  assert.equal(result.status, 1, "expected next build to reject the missing URL");
  assert.match(result.stdout + result.stderr, /NEXT_PUBLIC_TENNIS_WEB_APP_URL is not set/);
});
