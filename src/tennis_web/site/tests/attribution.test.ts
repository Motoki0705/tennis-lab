import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";

import { CC_BY_4_URL, parseAttribution } from "../src/lib/attribution";

const committed = readFileSync(new URL("../public/scene/ATTRIBUTION.txt", import.meta.url), "utf8");

test("the shipped notice credits the body models, links the licenses and states the changes", () => {
  const notice = parseAttribution(committed);
  const prose = notice.blocks.flatMap((b) => (b.kind === "prose" ? [b.text] : []));
  const links = notice.blocks.flatMap((b) => (b.kind === "links" ? b.links : []));

  assert.match(prose[0], /adapted from SMPL-X Body and SMPL Body, courtesy of the Max Planck Institute for Intelligent Systems/);
  assert.deepEqual(
    links.map((l) => l.href),
    ["https://smpl-x.is.tue.mpg.de/bodylicense.html", "https://smpl.is.tue.mpg.de/bodylicense.html", CC_BY_4_URL],
  );
  const changes = prose.find((p) => p.startsWith("Changes:"));
  assert.ok(changes, "the notice states what was changed");
  assert.match(changes, /only the positions of 512 \(farthest-point sampling\)/);
  assert.match(changes, /one of every 2 video frames/);
  assert.match(changes, /Mesh faces, model parameters and model files are not included/);
  assert.ok(prose.some((p) => /does not endorse/.test(p)));
});

test("hard-wrapped lines join into paragraphs and label lines become links", () => {
  const notice = parseAttribution(
    `Title\n\nFirst line\nsecond line.\nLicense: ${CC_BY_4_URL}\nOther: https://example.test/a\nAfter.\n`,
  );
  assert.equal(notice.title, "Title");
  assert.deepEqual(notice.blocks, [
    { kind: "prose", text: "First line second line." },
    {
      kind: "links",
      links: [
        { label: "License", href: CC_BY_4_URL },
        { label: "Other", href: "https://example.test/a" },
      ],
    },
    { kind: "prose", text: "After." },
  ]);
});

test("a notice without the CC BY 4.0 link or a title line is refused", () => {
  assert.throws(() => parseAttribution("Title\n\nNo license here.\n"), /must link the CC BY 4.0 license/);
  assert.throws(() => parseAttribution(`Two\nlines\n\nL: ${CC_BY_4_URL}\n`), /one-line title/);
});
