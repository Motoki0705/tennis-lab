import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

import { signServerToken } from "../src/lib/auth/token";

test("the server signer matches the token accepted by the Python API", () => {
  const [secret, sub, sid, expected] = readFileSync(
    new URL("../../tests/server-token.txt", import.meta.url), "utf8",
  ).trimEnd().split("\n");
  const identity = { aud: "tennis-web-api", sub, sid } as const;
  assert.equal(signServerToken(identity, secret, 1000), expected);
  assert.throws(() => signServerToken(identity, ""), /TENNIS_WEB_API_SECRET/);
});
