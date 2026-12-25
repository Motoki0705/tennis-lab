/**
 * What stands in for the 3D of the stage. For a browser that cannot draw it:
 * the same scenes, seen from above on the court and as line figures for a
 * swing. Until it is there: the still court.
 */
import assert from "node:assert/strict";
import test from "node:test";
import { renderToStaticMarkup } from "react-dom/server";
import { PerspectiveCamera, Vector3 } from "three";

import { StageBackdrop } from "../src/components/court/court-backdrop";
import { FlatCourt, FlatForm } from "../src/components/stage/stage-flat";
import { formMeasures, formValue } from "../src/lib/analysis/form";
import { changeFormChoice, formStudy } from "../src/lib/analysis/form-study";
import { COURT } from "../src/lib/court/geometry";
import { demoShotMotions } from "../src/lib/demo/motion";
import { shotClips } from "../src/lib/motion/clip";
import { coveredShares, fitView, rallyBox, standingView } from "../src/lib/stage/camera";
import { formScene } from "../src/lib/stage/form-scene";
import type { SceneShot } from "../src/lib/stage/scene";
import { pointPaths, sectionScene, SHOT_SECTIONS } from "../src/lib/stage/section-scenes";
import { demoPages } from "./support/pages";

const pages = demoPages();
const visibleText = (html: string) => html.replace(/<title>.*?<\/title>/g, "").replace(/<[^>]*>/g, " ");
const drawnShots = (html: string) => [...html.matchAll(/data-flat-shot="([^"]+)"/g)].map(([, id]) => id);

test("the court from above draws every shot of a section once, with the numbers of its floor", () => {
  for (const page of pages) for (const player of page.players) for (const id of SHOT_SECTIONS) {
    const scene = sectionScene(page, player, id, null);
    if (scene === null) continue;
    const html = renderToStaticMarkup(<FlatCourt {...scene} focusId={null} onReplay={() => {}} />);
    assert.deepEqual(drawnShots(html), scene.shots.map(({ shotId }) => shotId), `${page.match.id} ${player.id} ${id}`);
    assert.ok(html.includes(`<title>${scene.title}`) || html.includes(`aria-label="${scene.title}`), scene.title);
    const text = visibleText(html);
    for (const zone of scene.zones) assert.ok(text.includes(zone.title) && text.includes(zone.value!), `${id} ${zone.id}`);
  }
});

test("both pairs hit up the picture, and a spot shows its call", () => {
  const spot = (shotId: string, x: number, y: number, call: "in" | "out" | "unknown"): SceneShot => ({ shotId, pointId: "p", tone: "t", flight: null, contact: null, landing: { x, y, call }, label: shotId });
  const draw = (side: "A" | "B", shots: SceneShot[]) => renderToStaticMarkup(
    <FlatCourt title="t" side={side} shots={shots} tones={[{ id: "t", label: "t", color: "#fff", count: shots.length }]} zones={[]} marks="landing" focusId={null} onReplay={null} />);
  const at = (html: string) => {
    const [, x, y] = /data-flat-shot[^>]*>.*?<circle cx="([-\d.]+)" cy="([-\d.]+)"/.exec(html)!;
    return [Number(x), Number(y)];
  };
  // Pair B plays from positive y: the same shot, turned by half a turn, stands at the same place.
  assert.deepEqual(at(draw("A", [spot("s", 2, 9, "in")])), at(draw("B", [spot("s", -2, -9, "in")])));
  assert.deepEqual(at(draw("A", [spot("s", 2, 9, "in")])), [2, 9]);
  const body = (call: "in" | "out" | "unknown") => /data-flat-shot[^>]*>(.*?)<\/g>/.exec(draw("A", [spot("s", 2, 9, call)]))![1];
  assert.match(body("in"), /<circle[^>]*fill="currentColor"/);
  assert.match(body("unknown"), /<circle[^>]*fill="none"/);
  assert.match(body("out"), /<path/);
});

test("a point is drawn from above although nobody knows who hit one of its balls", () => {
  const [page] = pages;
  const point = page.points.find(({ shots }) => shots.length > 2)!;
  const open = { ...point, shots: point.shots.map((shot, i) => (i === 1 ? { ...shot, hitterId: null, hitterSide: null, hitterName: null } : shot)) };
  const html = renderToStaticMarkup(<FlatCourt {...pointPaths(page, open)} title="" side="A" zones={[]} marks="landing" focusId={null} onReplay={null} />);
  assert.equal(html.match(/data-flat-shot=/g)?.length, point.shots.length);
});

test("a swing without 3D shows both figures at the contact, with the values of the comparison", async () => {
  const page = pages[0];
  let figures = 0;
  for (const player of page.players) {
    const { groups } = page.byPlayer[player.id].form!;
    for (const { stroke } of groups.slice(0, 2)) {
      const study = formStudy(page, player, changeFormChoice(null, { stroke }))!;
      const scene = formScene(study);
      const clips = await Promise.all(scene.actors.map(async (actor) => {
        const own = await shotClips(demoShotMotions(page.match.id, actor.playerId, stroke, "best_estimate")!);
        return own.get(actor.shot.shotId) ?? null;
      }));
      const html = renderToStaticMarkup(<FlatForm scene={scene} clips={clips} />);
      assert.equal(html.match(/data-flat-figure=/g)!.length, scene.actors.length);
      const text = visibleText(html);
      for (const { shot } of scene.actors) {
        const value = shot.values[scene.measure];
        if (value !== undefined) assert.ok(text.includes(formValue(scene.measure, value)), `${player.id} ${stroke}`);
      }
      // A head for every body, and no body for a shot whose motion is missing.
      figures += clips.filter((clip) => clip !== null).length;
      assert.equal(html.match(/r="0\.1"/g)?.length ?? 0, clips.filter((clip) => clip !== null).length);
      const waiting = renderToStaticMarkup(<FlatForm scene={scene} clips={null} />);
      assert.equal(waiting.match(/data-flat-figure=/g)!.length, scene.actors.length, "the measures are drawn before the bodies arrive");
      assert.doesNotMatch(waiting, /r="0\.1"/);
    }
  }
  assert.ok(figures >= 8);
});

test("the numbers of two swings never stand on the same spot", async () => {
  const page = pages[0];
  let crowded = 0;
  for (const player of page.players) for (const { stroke } of page.byPlayer[player.id].form!.groups) for (const measure of formMeasures(stroke)) {
    const scene = formScene(formStudy(page, player, changeFormChoice(changeFormChoice(null, { stroke }), { measure }))!);
    const html = renderToStaticMarkup(<FlatForm scene={scene} clips={null} />);
    // Left and top of each tag in percent, and whether it hangs below its point.
    const tags = [...html.matchAll(/style="left:([-\d.]+)%;top:([-\d.]+)%"><div class="([^"]+)"/g)].map(([, left, top, name]) => ({ left: Number(left), top: Number(top), below: !name.includes("-translate-y-full") }));
    if (tags.length < 2) continue;
    const [a, b] = tags;
    if (Math.abs(a.left - b.left) < 12 && Math.abs(a.top - b.top) < 4) {
      assert.notEqual(a.below, b.below, `${player.id} ${stroke} ${measure}`);
      crowded++;
    }
  }
  assert.ok(crowded > 0);
});

test("until the 3D is there the still court stands where its first view will show it", () => {
  const { doublesHalfWidth: D, halfLength: L } = COURT;
  const corners = (html: string) => [...html.matchAll(/data-still-court.*?<path d="M([^Z]+)Z"/g)].map(([, path]) => path.split("L").map((point) => point.split(" ").map(Number)));
  // The stage beside the text on two screens, above it on a phone and on an open foldable, in pixels.
  for (const [width, height] of [[950, 844], [1424, 1024], [390, 312], [700, 387]]) {
    const covered = { top: 76, bottom: 88, left: 8, right: 8 };
    const camera = new PerspectiveCamera(0, width / height, 0.1, 160);
    const { position, target, fovDeg } = fitView(standingView("behind", "A", rallyBox("A")), width / height, coveredShares(covered, width, height));
    camera.fov = fovDeg;
    camera.up.set(0, 0, 1);
    camera.position.set(...position);
    camera.lookAt(...target);
    camera.updateProjectionMatrix();
    camera.updateMatrixWorld();
    const [drawn, ...others] = corners(renderToStaticMarkup(<StageBackdrop size={{ width, height, covered }} />));
    assert.equal(others.length, 0);
    ([[-D, -L], [D, -L], [D, L], [-D, L]] as const).forEach(([x, y], i) => {
      const seen = new Vector3(x, y, 0).project(camera);
      const apart = Math.hypot(((seen.x + 1) / 2) * width - drawn[i][0], ((1 - seen.y) / 2) * height - drawn[i][1]);
      assert.ok(apart < 0.5, `corner ${i} of ${width}×${height} is ${apart.toFixed(1)} px off`);
    });
  }
  // Before the size is known there is one for a high and one for a low stage; the page shows either.
  const usual = renderToStaticMarkup(<StageBackdrop />);
  assert.equal(corners(usual).length, 2);
  assert.equal(new Set([...usual.matchAll(/ id="([^"]+)"/g)].map(([, id]) => id)).size, 2);
});
