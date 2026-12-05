import assert from "node:assert/strict";
import { readdirSync, readFileSync } from "node:fs";
import { test } from "node:test";

import { stageLayout } from "../src/lib/stage-layout";

// GLSL ES leaves smoothstep(edge0, edge1, x) undefined when edge0 >= edge1, so a
// fall-off must be written as 1.0 - smoothstep(low, high, x). The shaders live in
// template strings; this reads them as text and checks every call's edges.
const HERO = new URL("../src/components/hero/", import.meta.url);

/** The argument lists of every smoothstep(...) call, split at top-level commas. */
function smoothstepCalls(source: string): string[][] {
  const calls: string[][] = [];
  for (let at = source.indexOf("smoothstep("); at !== -1; at = source.indexOf("smoothstep(", at + 1)) {
    const args: string[] = [];
    let depth = 0;
    let current = "";
    for (let i = at + "smoothstep(".length; i < source.length; i++) {
      const c = source[i];
      if (c === "(") depth++;
      if (c === ")" && depth-- === 0) break;
      if (c === "," && depth === 0) {
        args.push(current.trim());
        current = "";
      } else current += c;
    }
    args.push(current.trim());
    calls.push(args);
  }
  return calls;
}

test("every smoothstep in the hero shaders has ascending edges", () => {
  let literal = 0;
  let fade = 0;
  for (const name of readdirSync(HERO).filter((n) => n.endsWith(".ts"))) {
    for (const [edge0, edge1, x] of smoothstepCalls(readFileSync(new URL(name, HERO), "utf8"))) {
      const where = `${name}: smoothstep(${edge0}, ${edge1}, ${x})`;
      if (edge0 === "uFade.z" && edge1 === "uFade.w") {
        fade++; // checked against every layout below
      } else {
        assert.ok(/^-?\d+(\.\d+)?$/.test(edge0) && /^-?\d+(\.\d+)?$/.test(edge1), `${where}: edges must be literals or uFade.zw`);
        assert.ok(Number(edge0) < Number(edge1), `${where}: edge0 must be below edge1`);
        literal++;
      }
    }
  }
  assert.ok(literal >= 8 && fade === 2, `found ${literal} literal and ${fade} fade calls; the scan lost some`);
});

test("the screen fades rise from start to end on every layout", () => {
  for (const [width, height] of [[320, 568], [390, 844], [767, 1024], [1024, 768], [1440, 900], [2560, 1080]]) {
    const layout = stageLayout(width, height);
    for (const [slot, fade] of [["ribbon", layout.ribbon.fade], ["rally", layout.rally.fade]] as const) {
      assert.ok(fade[2] < fade[3], `${width}x${height} ${slot}: fade start ${fade[2]} must be below end ${fade[3]}`);
    }
  }
});

test("the scan finds edges inside nested calls", () => {
  assert.deepEqual(smoothstepCalls("a = smoothstep(f(1.0, 2.0), 0.5, g(x));"), [["f(1.0, 2.0)", "0.5", "g(x)"]]);
});
