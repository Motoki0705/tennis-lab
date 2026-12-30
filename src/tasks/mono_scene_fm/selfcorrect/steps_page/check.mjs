// The page has to find the points where the scoring puts them, within one pixel.
// node check.mjs PAGE CHECK, called by build.py before the page gets its place.
import { readFileSync, readdirSync } from "node:fs";
import { join } from "node:path";

const [page, check] = process.argv.slice(2);
const { projector, unpack } = await import(join(page, "scene.js"));
const read = (...path) => JSON.parse(readFileSync(join(...path), "utf8"));
const data = read(page, "data.json");
const LIMIT = 1;
let files = 0;

for (const view of data.views) {
  const project = projector(view.camera);
  for (const key of data.generations) {
    const packed = read(page, "views", view.id, `${key}.json`);
    const seen = read(check, `views-${view.id}-${key}.json`);
    const bytes = Buffer.from(seen.px, "base64");
    const px = new Float32Array(bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.length));
    const points = unpack(packed);
    const [steps, , count] = packed.shape;
    let at = 0, compared = 0, worst = 0;
    for (let step = 0; step < steps; step++)
      for (const frame of seen.times)
        for (let point = 0; point < count; point++, at += 2) {
          if (Number.isNaN(px[at])) continue;
          const [u, v, front] = project(...points.get(step, frame, point));
          const gap = front ? Math.hypot(u - px[at], v - px[at + 1]) : Infinity;
          worst = Math.max(worst, gap);
          compared++;
        }
    if (at !== px.length || !compared || !(worst <= LIMIT)) {
      console.error(`${view.id} ${key}: ${worst} px apart, ${compared} points`);
      process.exit(1);
    }
    console.log(`${view.id} ${key}: ${worst.toFixed(3)} px at most, ${compared} points`);
    files++;
  }
}
if (files !== data.views.length * data.generations.length || files !== readdirSync(check).length) {
  console.error("Some views were not compared");
  process.exit(1);
}
