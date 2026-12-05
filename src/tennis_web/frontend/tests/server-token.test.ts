import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

import { signServerToken } from "../src/lib/auth/token";

test("the server signer matches the token accepted by the Python API", () => {
  const [secret, sub, expected] = readFileSync(
    new URL("../../tests/server-token.txt", import.meta.url), "utf8",
  ).trimEnd().split("\n");
  assert.equal(signServerToken({ aud: "tennis-web-api", sub }, secret, 1000), expected);
  assert.throws(() => signServerToken({ aud: "tennis-web-api", sub }, ""), /TENNIS_WEB_API_SECRET/);
});
