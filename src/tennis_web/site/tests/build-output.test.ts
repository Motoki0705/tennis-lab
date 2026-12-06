import assert from "node:assert/strict";
import { readdirSync, readFileSync, statSync } from "node:fs";
import { extname, join, relative } from "node:path";
import { test } from "node:test";

import { parseAppUrl } from "../src/lib/app-url";
import { CC_BY_4_URL } from "../src/lib/attribution";

// Run after `npm run build`: the static export is what a host serves verbatim.
const OUT = new URL("../out/", import.meta.url).pathname;
const TEXT = new Set([".html", ".js", ".css", ".json", ".txt", ".svg"]);
const FORBIDDEN = [
  /\/home\/[a-z]/i,
  /[A-Z]:\\\\Users/,
  /postgres(ql)?(\+\w+)?:\/\//i,
  /TENNIS_WEB_(DATABASE_URL|DATA_SOURCE|C16_DIR)/,
  /-----BEGIN [A-Z ]*PRIVATE KEY-----/,
  // An address carrying a password (`user:password@`). Bundles legitimately contain
  // "https://a@b" in a URL feature test, so user-name-only addresses are checked on links below.
  /https?:\/\/[^\s"'`\/@<>?#:]*:[^\s"'`\/@<>?#]*@/i,
];

function files(dir: string): string[] {
  return readdirSync(dir).flatMap((name) => {
    const path = join(dir, name);
    return statSync(path).isDirectory() ? files(path) : [path];
  });
}

test("the static export carries no local paths, server settings or keys", () => {
  const all = files(OUT);
  assert.ok(all.length > 0, "out/ is empty; run npm run build first");
  for (const path of all) {
    const name = relative(OUT, path);
    assert.ok(!/(^|\/)\.env/.test(name), `${name} must not be published`);
    assert.ok(extname(name) !== ".map", `${name}: source maps are not published`);
    if (!TEXT.has(extname(name))) continue;
    const text = readFileSync(path, "utf8");
    for (const pattern of FORBIDDEN) assert.ok(!pattern.test(text), `${name} matches ${pattern}`);
  }
});

test("no published link carries a user name, password, query or fragment", () => {
  const pages = files(OUT).filter((path) => extname(path) === ".html");
  assert.ok(pages.length > 0);
  for (const path of pages) {
    for (const [, href] of readFileSync(path, "utf8").matchAll(/href="(https?:\/\/[^"]*)"/g)) {
      const raw = href.replaceAll("&amp;", "&");
      const url = new URL(raw);
      assert.equal(url.username + url.password, "", `${relative(OUT, path)} links an address with credentials`);
      assert.ok(!/[?#]/.test(raw), `${relative(OUT, path)} links an address with a query or fragment`);
    }
  }
});

test("the page links to the app address given at build time", () => {
  const html = readFileSync(join(OUT, "index.html"), "utf8");
  const href = parseAppUrl(process.env.NEXT_PUBLIC_TENNIS_WEB_APP_URL).replaceAll("&", "&amp;");
  assert.ok(html.includes(`href="${href}"`), `index.html does not link to ${href}`);
});

test("the body points ship with their attribution and a credits page links it", () => {
  const notice = readFileSync(join(OUT, "scene/ATTRIBUTION.txt"), "utf8");
  const committed = readFileSync(new URL("../public/scene/ATTRIBUTION.txt", import.meta.url), "utf8");
  assert.equal(notice, committed, "out/scene/ATTRIBUTION.txt must be the committed notice");
  const descriptor = JSON.parse(readFileSync(join(OUT, "scene/rally.json"), "utf8"));
  assert.equal(descriptor.license.attribution, "ATTRIBUTION.txt");

  const credits = readFileSync(join(OUT, "credits.html"), "utf8");
  assert.ok(credits.includes(`href="${CC_BY_4_URL}"`), "credits.html links the CC BY 4.0 license");
  assert.ok(credits.includes("courtesy of the Max Planck Institute for Intelligent Systems"));
  assert.ok(credits.includes('href="/scene/ATTRIBUTION.txt"'), "credits.html links the plain-text notice");
  const home = readFileSync(join(OUT, "index.html"), "utf8");
  assert.ok(home.includes('href="/credits"'), "index.html links the credits page");
});

test("the homepage links the public service policies", () => {
  const home = readFileSync(join(OUT, "index.html"), "utf8");
  const privacy = readFileSync(join(OUT, "privacy.html"), "utf8");
  const terms = readFileSync(join(OUT, "terms.html"), "utf8");
  assert.ok(home.includes('href="/privacy"'));
  assert.ok(home.includes('href="/terms"'));
  assert.ok(privacy.includes("アカウント識別子"));
  assert.ok(terms.includes('href="/privacy"'));
  const contact = process.env.TENNIS_WEB_CONTACT_EMAIL?.trim();
  if (contact) assert.ok(privacy.includes(`href="mailto:${contact}"`));
});
