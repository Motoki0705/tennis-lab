import assert from "node:assert/strict";
import { test } from "node:test";

import { APP_URL_ENV, parseAppUrl } from "../src/lib/app-url";

/** Refused with `reason`, naming the variable and never echoing any part of the value. */
function assertRefused(raw: string | undefined, reason: RegExp) {
  assert.throws(
    () => parseAppUrl(raw),
    (error: Error) => {
      assert.match(error.message, reason, `${raw}: ${error.message}`);
      assert.ok(error.message.startsWith(APP_URL_ENV), `${raw}: names the variable`);
      assert.ok(error.message.includes("http(s)://host[:port][/path]"), `${raw}: states the accepted form`);
      assert.ok(!/dummy/i.test(error.message), `${raw}: echoes the value`);
      return true;
    },
  );
}

test("accepts http(s)://host[:port][/path] and returns it unchanged", () => {
  for (const raw of [
    "http://localhost:3000",
    "http://localhost:3000/",
    "https://app.example.test",
    "https://app.example.test/login",
    "https://app.example.test:8443/tennis/matches/",
    "http://127.0.0.1:3700",
    "http://[::1]:3000/",
    "https://app.example.test/a%20b/@team",
  ]) {
    assert.equal(parseAppUrl(raw), raw);
  }
});

test("refuses a missing, relative or non-web address instead of guessing one", () => {
  assertRefused(undefined, /is not set/);
  assertRefused("  ", /is not set/);
  assertRefused("/matches", /is not a URL/);
  assertRefused("dummy-secret-path", /is not a URL/);
  assertRefused("localhost:3000", /must use http or https/);
  assertRefused("javascript:alert(1)", /must use http or https/);
  assertRefused("ftp://dummy-host/", /must use http or https/);
  assertRefused("http://dummy-host:99999/", /is not a URL/);
});

test("refuses credentials in the address", () => {
  for (const raw of [
    "https://dummy-user:dummy-pass@app.example.test/",
    "https://dummy-user@app.example.test/",
    "http://:dummy-pass@localhost:3000",
  ]) {
    assertRefused(raw, /must not contain a user name or password/);
  }
});

test("refuses a query or fragment, where tokens travel", () => {
  for (const raw of [
    "https://app.example.test/?access_token=dummy-token",
    "https://app.example.test/login#access_token=dummy-token",
    "http://localhost:3000?dummy",
    "http://localhost:3000/#",
    "http://localhost:3000/?",
  ]) {
    assertRefused(raw, /must not have a query or fragment/);
  }
});

test("refuses input the URL parser would quietly repair", () => {
  for (const raw of [
    "http:/localhost:3000", // missing slash
    "http:localhost:3000", // missing slashes
    "https:///app.example.test", // extra slash
    "http:\\\\localhost:3000", // backslashes
    "http://localhost:3000\\dummy", // backslash in the path
    " http://localhost:3000", // leading space
    "http://localhost:3000\n", // trailing newline
    "http://local\thost:3000", // tab inside
    "HTTP://localhost:3000", // uppercase scheme
    "http://localhost:/dummy", // empty port
    "http://例え.test/", // not punycode
  ]) {
    assertRefused(raw, /is not written in the accepted form/);
  }
});
