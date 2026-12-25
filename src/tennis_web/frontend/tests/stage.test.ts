/**
 * The 3D stage as data: where the camera stands, how time runs, what a ball's
 * path is, and which shots each section puts on the court.
 */
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

import * as THREE from "three";

import { LabelBoard } from "../src/components/stage/labels";
import { CameraDirector } from "../src/components/stage/three/director";
import type { FormShot } from "../src/lib/analysis/form";
import { changeFormChoice, formStudy } from "../src/lib/analysis/form-study";
import { formationKeyText } from "../src/lib/analysis/formation";
import { KEY_NUMBERS } from "../src/lib/analysis/key-numbers";
import { OWN_ERROR_KINDS } from "../src/lib/analysis/point-finish";
import type { ShotTrajectory } from "../src/lib/contract/types";
import { COURT, DEPTH_LABEL } from "../src/lib/court/geometry";
import { demoServeAnalysis } from "../src/lib/demo/generate";
import { JOINT } from "../src/lib/motion/rig";
import { bodyBox, boxCorners, type CameraPose, COURT_BOX, coveredShares, fitView, rallyBox, standingView, type StageView, type Vec3, VIEW_IDS, viewAxes } from "../src/lib/stage/camera";
import { PlaybackClock } from "../src/lib/stage/clock";
import { courtToWorld } from "../src/lib/stage/coords";
import { flightCurve, flightOf, type FlightPoint } from "../src/lib/stage/flight";
import { actorMarks, actorOffset, formScene, formView } from "../src/lib/stage/form-scene";
import { DEPTH_COLOR, ERROR_COLOR, OUTCOME_COLOR, PAIR_COLOR, STAGE } from "../src/lib/stage/palette";
import { clockText, goToShot, replayRange, shotAt } from "../src/lib/stage/replay";
import { type SceneShot, sceneView, type ShotScene, typicalShot } from "../src/lib/stage/scene";
import { openingPoint, sectionScene, SHOT_SECTIONS } from "../src/lib/stage/section-scenes";
import { demoPages } from "./support/pages";

const pages = demoPages();
const close = (actual: number, expected: number, within = 1e-6, what = "") => assert.ok(Math.abs(actual - expected) <= within, `${what} ${actual} is not ${expected}`);
const minus = (a: Vec3, b: Vec3): Vec3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const dot = (a: Vec3, b: Vec3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

// ---- The camera ------------------------------------------------------------

/** Where a camera stands as seen from what it looks at. */
function stance({ position, target }: CameraPose): { azimuthDeg: number; elevationDeg: number } {
  const [x, y, z] = minus(position, target);
  return { azimuthDeg: (Math.atan2(x, -y) * 180) / Math.PI, elevationDeg: (Math.atan2(z, Math.hypot(x, y)) * 180) / Math.PI };
}

/** Where a camera sees a point, -1 to 1 from left to right and bottom to top. */
function seenAt(view: StageView, aspect: number, insets: Parameters<typeof fitView>[2], point: Vec3): [number, number] {
  const pose = fitView(view, aspect, insets);
  const { back, right, up } = viewAxes(stance(pose));
  const d = minus(point, pose.position);
  const tan = Math.tan((pose.fovDeg * Math.PI) / 360);
  return [dot(d, right) / (-dot(d, back) * tan * aspect), dot(d, up) / (-dot(d, back) * tan)];
}

test("every view shows its whole subject between the caption and the controls, as large as it fits", () => {
  const free = { top: 0.18, bottom: 0.27, left: 0.02, right: 0.04 };
  const views = VIEW_IDS.flatMap((id) => (["A", "B"] as const).flatMap((side) => [standingView(id, side), standingView(id, side, rallyBox(side), true)]));
  for (const view of views) {
    for (const aspect of [0.7, 1.1, 1.9, 3.2]) {
      const seen = view.subject.map((point) => seenAt(view, aspect, free, point));
      const [x, y] = [seen.map(([value]) => value), seen.map(([, value]) => value)];
      const [left, right, low, high] = [-1 + 2 * free.left, 1 - 2 * free.right, -1 + 2 * free.bottom, 1 - 2 * free.top];
      assert.ok(Math.min(...x) >= left - 1e-3 && Math.max(...x) <= right + 1e-3 && Math.min(...y) >= low - 1e-3 && Math.max(...y) <= high + 1e-3);
      // One of the two directions is filled.
      const fill = Math.max((Math.max(...x) - Math.min(...x)) / (right - left), (Math.max(...y) - Math.min(...y)) / (high - low));
      close(fill, 1, 5e-3, "fill");
    }
  }
  assert.throws(() => fitView(views[0], 0), /aspect/);
  assert.throws(() => fitView(views[0], 1, { top: 0.6, bottom: 0.4, left: 0, right: 0 }), /cover/);
  assert.throws(() => fitView({ ...views[0], subject: [] }, 1), /something to show/);
});

test("the camera stands where the subject fills the canvas in both directions, as far as its view allows", () => {
  const free = { top: 0.2, bottom: 0.2, left: 0.02, right: 0.02 };
  for (const id of ["behind", "side"] as const) {
    const view = standingView(id, "A", rallyBox("A"));
    const [lowest, highest] = view.elevationDeg as readonly [number, number];
    // From a canvas far wider than high to one far higher than wide.
    const stands = [6, 2.4, 2, 1.1, 0.9, 0.3].map((aspect) => {
      const seen = view.subject.map((point) => seenAt(view, aspect, free, point));
      const [across, upright] = [0, 1].map((k) => Math.max(...seen.map((at) => at[k])) - Math.min(...seen.map((at) => at[k])));
      return { elevation: stance(fitView(view, aspect, free)).elevationDeg, across: across / 2 / 0.96, upright: upright / 2 / 0.6 };
    });
    const [wide, high] = [stands[0], stands.at(-1)!];
    [wide.elevation, high.elevation].forEach((value, i) => close(value, [lowest, highest][i], 1e-6, id));
    assert.ok(wide.across < 0.9 && high.upright < 0.9, "at its ends one direction stays partly empty");
    const between = stands.filter(({ elevation }) => elevation > lowest + 0.01 && elevation < highest - 0.01);
    assert.ok(between.length > 0, id);
    for (const { across, upright } of between) [across, upright].forEach((share) => close(share, 1, 5e-3, id));
    for (let i = 1; i < stands.length; i++) assert.ok(stands[i].elevation >= stands[i - 1].elevation - 1e-6, "the higher the canvas, the higher the camera");
  }
});

test("from above, the court lies on a low stage with the shown pair hitting to the right, and else stands with them hitting up", () => {
  for (const side of ["A", "B"] as const) {
    const own = side === "A" ? -COURT.halfLength : COURT.halfLength;
    const ends = (aspect: number) => [own, -own].map((y) => seenAt(standingView("top", side), aspect, undefined, [0, y, 0]));
    for (const [aspect, along, across] of [[2.2, 0, 1], [1.3, 1, 0], [0.6, 1, 0]] as const) {
      const [near, far] = ends(aspect);
      assert.ok(near[along] < -0.4 && far[along] > 0.4, `${side} ${aspect}`);
      close(near[across], far[across], 0.05, `${side} ${aspect}`);
    }
  }
});

test("controls cover shares of the canvas, and never more than leaves room for the subject", () => {
  const controls = { top: 60, bottom: 100, left: 8, right: 12 };
  assert.deepEqual(coveredShares(controls, 400, 1000), { top: 0.06, bottom: 0.1, left: 0.02, right: 0.03 });
  // Too small for them: the two sides keep their proportion.
  const small = coveredShares(controls, 10, 200);
  close(small.top + small.bottom, 0.45);
  close(small.bottom / small.top, 100 / 60);
  close(small.left + small.right, 0.45);
  for (const [width, height] of [[1, 1], [10, 200], [390, 60], [1440, 844]]) fitView(standingView("behind", "A"), width / height, coveredShares(controls, width, height));
});

test("both pairs see the court from their own end, with their right on the right", () => {
  for (const id of VIEW_IDS) {
    const near = seenAt(standingView(id, "A"), 1.3, undefined, [2, -9, 1]);
    const far = seenAt(standingView(id, "B"), 1.3, undefined, [-2, 9, 1]);
    near.forEach((value, k) => close(value, far[k], 1e-6, id));
  }
  const [mine, theirs] = [[0, -COURT.halfLength, 0], [0, COURT.halfLength, 0]].map((point) => seenAt(standingView("behind", "A"), 1.3, undefined, point as unknown as Vec3));
  assert.ok(mine[1] < theirs[1], "the own baseline is the lower one");
  assert.ok(seenAt(standingView("behind", "A"), 1.3, undefined, [3, -9, 0])[0] > 0);
  // The ground behind the own baseline is in a rally's picture, the other end as in a still scene.
  assert.ok(rallyBox("A").min[1] < COURT_BOX.min[1] && rallyBox("A").max[1] === COURT_BOX.max[1]);
  assert.deepEqual(boxCorners(rallyBox("B")).map(([x, y, z]) => [x, -y, z]).sort(), boxCorners(rallyBox("A")).map((corner) => [...corner]).sort());
});

test("the player a scene stands on the court is whole in the picture, also far outside the lines", () => {
  const free = { top: 0.18, bottom: 0.12, left: 0.02, right: 0.02 };
  const scene = (side: "A" | "B", x: number, y: number): ShotScene => ({
    ...sectionScene(pages[0], pages[0].players[0], "pressure", null)!, side, stillShotId: "still",
    shots: [{ shotId: "still", pointId: "p", tone: "important", flight: null, contact: [x, y, 0.8], landing: null, label: "" }],
  });
  for (const id of VIEW_IDS) for (const side of ["A", "B"] as const) for (const aspect of [0.9, 1.1, 2.2]) {
    const turn = side === "A" ? 1 : -1;
    for (const [x, y] of [[-9 * turn, -13 * turn], [2 * turn, -16.5 * turn]]) {
      for (const corner of boxCorners(bodyBox([x, y]))) {
        const [across, upright] = seenAt(sceneView(scene(side, x, y), id), aspect, free, corner);
        assert.ok(across > -1 + 2 * free.left - 1e-3 && across < 1 - 2 * free.right + 1e-3 && upright > -1 + 2 * free.bottom - 1e-3 && upright < 1 - 2 * free.top + 1e-3, `${id} ${side} ${aspect}`);
      }
    }
    // Who stands on the court does not move the camera.
    const still = scene(side, 1, -9 * turn);
    const [camera, court] = [sceneView(still, id), standingView(id, side, still.box ?? undefined, still.raised)].map((view) => fitView(view, aspect, free).position);
    camera.forEach((value, k) => close(value, court[k], 0.02, `${id} ${side} ${aspect}`));
  }
});

// ---- The labels ------------------------------------------------------------

test("a measured number stands clear of the controls and the caption, and no label is cut at an edge", () => {
  const [width, height] = [400, 300];
  const camera = new THREE.PerspectiveCamera(34, width / height, 0.1, 160);
  camera.position.set(0, 6, 14);
  camera.lookAt(0, 0, 0);
  camera.updateMatrixWorld();
  /** The place on the court that is seen at this point of the picture. */
  const placeAt = (x: number, y: number): Vec3 => {
    const spot = new THREE.Vector3((x / width) * 2 - 1, 1 - (y / height) * 2, 0.9).unproject(camera);
    return [spot.x, -spot.z, spot.y];
  };
  const element = (w: number, h: number, left = 0, top = 0) => ({
    style: {} as Record<string, string>, offsetWidth: w, offsetHeight: h, getBoundingClientRect: () => ({ left, top, right: left + w, bottom: top + h }),
  });
  /** Where the labels end up; null for one that is left out. Their points are given in the picture, and each stands on its point. */
  const placed = (labels: Record<string, readonly [x: number, y: number]>) => {
    const board = new LabelBoard();
    const elements = Object.fromEntries(Object.entries(labels).map(([id, at]) => {
      board.place(id, placeAt(...at));
      return [id, element(80, 30)];
    }));
    const covers = { "cover:caption": element(180, 60), "cover:controls": element(360, 50, 20, 240) };
    for (const [id, part] of Object.entries({ ...elements, ...covers })) board.ref(id)(part as unknown as HTMLElement);
    board.project(camera, element(width, height) as unknown as HTMLElement, width, height);
    return Object.fromEntries(Object.entries(elements).map(([id, { style }]) => {
      const at = style.transform?.match(/translate3d\((-?[\d.]+)px, (-?[\d.]+)px/);
      if (style.visibility === "hidden" || !at) return [id, null];
      return [id, { left: Number(at[1]) - 40, right: Number(at[1]) + 40, top: Number(at[2]) - 30, bottom: Number(at[2]) }];
    }));
  };
  const free = placed({ "measure:a": [250, 150] })["measure:a"]!;
  [free.left - 210, free.bottom - 150].forEach((off) => close(off, 0, 0.11, "a number with room stands on its point"));
  // At, under and below the controls, over the caption, and two of them on the same spot.
  for (const at of [[200, 245], [200, 270], [200, 299], [90, 40], [90, 70]] as const) {
    const { "measure:a": a, "measure:b": b } = placed({ "measure:a": at, "measure:b": at });
    for (const box of [a!, b!]) {
      assert.ok(box.bottom <= 240.1 && (box.top >= 59.9 || box.left >= 179.9) && box.top >= -0.1, `${at}: ${JSON.stringify(box)}`);
    }
    assert.ok(a!.bottom <= b!.top + 0.1 || b!.bottom <= a!.top + 0.1, `${at}: one on the other`);
  }
  // A name moves in from the edge, and is left out where the page covers it.
  const names = placed({ "player:far": [390, 12], "player:near": [300, 292], "player:hidden": [60, 50] });
  assert.ok(names["player:far"]!.top >= -0.1 && names["player:far"]!.right <= 400.1);
  assert.deepEqual([names["player:near"], names["player:hidden"]], [null, null]);
});

test("the view through a player's eyes turns until it looks at its aim, also when no playback asks for frames", () => {
  const world = (point: Vec3) => new THREE.Vector3(...courtToWorld(point));
  const [eye, ball]: Vec3[] = [[1, -10, 1.7], [5, -7, 1]];
  const directed = () => {
    const camera = new THREE.PerspectiveCamera(34, 1.5);
    camera.position.set(0, 9, 26);
    return { camera, director: new CameraDirector(camera) };
  };
  const looksAtBall = (camera: THREE.PerspectiveCamera) => {
    assert.deepEqual([camera.position.distanceTo(world(eye)), camera.fov], [0, 62]);
    close(camera.getWorldDirection(new THREE.Vector3()).angleTo(world(ball).sub(world(eye))), 0, 1e-3);
  };
  const slow = directed();
  let frames = 1;
  while (slow.director.look(eye, ball, 62, 1 / 60, true)) assert.ok(++frames < 120, "it arrives within two seconds");
  assert.ok(frames > 10, "it turns there");
  looksAtBall(slow.camera);
  // For people who reduce motion it is there at once.
  const still = directed();
  assert.equal(still.director.look(eye, ball, 62, 1 / 60, false), false);
  looksAtBall(still.camera);
});

// ---- Time ------------------------------------------------------------------

test("a clock plays at its rate, stops at its end and starts over from there", () => {
  const clock = new PlaybackClock(1, 3);
  let told = 0;
  const leave = clock.subscribe(() => told++);
  assert.equal(clock.advance(0.5), false, "a clock at rest does not move");
  clock.play();
  assert.equal(clock.advance(0.5), true);
  close(clock.time, 1.5);
  clock.setRate(0.25);
  clock.advance(1);
  close(clock.time, 1.75);
  clock.setRate(1);
  clock.advance(9);
  assert.deepEqual([clock.time, clock.playing], [3, false]);
  clock.play();
  assert.deepEqual([clock.time, clock.playing], [1, true]);
  assert.ok(told >= 6);
  leave();
  const before = told;
  clock.seek(99);
  assert.deepEqual([clock.time, told], [3, before]);
  assert.throws(() => new PlaybackClock(2, 2), /end after its start/);
});

test("a swing runs into the contact, rests there once and then repeats", () => {
  const clock = new PlaybackClock(-1.2, 0.6, { at: -0.7, rate: 0.5, loop: true });
  clock.playTo(0);
  while (clock.playing) clock.advance(0.1);
  assert.equal(clock.time, 0, "it stands exactly on the contact, not a frame past it");
  clock.play();
  clock.advance(1.3);
  assert.deepEqual([clock.time, clock.playing], [-1.2, true], "the second time it runs through and starts over");
  // A hand on the scrubber takes the rest away.
  clock.seek(-1);
  clock.playTo(0);
  clock.seek(-0.5);
  clock.advance(1.4);
  close(clock.time, 0.2);
  clock.pause();
  clock.playTo(0);
  assert.deepEqual([clock.time, clock.playing], [0, false], "a clock past the contact goes back to it");
});

test("a clock nobody can see stands still, still playing, and goes on from there", () => {
  const clock = new PlaybackClock(0, 10);
  clock.play();
  clock.advance(1);
  clock.suspend(true);
  assert.deepEqual([clock.advance(5), clock.time, clock.playing], [false, 1, true]);
  // What is started meanwhile waits too.
  clock.seek(3);
  clock.playTo(4);
  assert.equal(clock.advance(5), false);
  clock.suspend(false);
  clock.advance(0.5);
  assert.deepEqual([clock.time, clock.playing], [3.5, true]);
  clock.advance(5);
  assert.deepEqual([clock.time, clock.playing], [4, false]);
});

test("stepping goes ball by ball, at rest and while the point plays", () => {
  const shots = [2, 3.4, 4.8, 6.2, 7.6, 9].map((timeSec) => ({ timeSec }));
  const clock = new PlaybackClock(0.4, 11.2);
  const on = () => { const shot = shotAt(shots, clock.toward); return shot === null ? 0 : shots.indexOf(shot) + 1; };
  const press = (step: 1 | -1, times: number) => Array.from({ length: times }, () => { goToShot(clock, shots[on() + step - 1]); return on(); });
  assert.deepEqual([on(), ...press(1, 6), ...press(-1, 5)], [0, 1, 2, 3, 4, 5, 6, 5, 4, 3, 2, 1]);
  assert.equal(clock.time, 2, "at rest it stands on the contact");
  clock.play();
  assert.deepEqual([...press(1, 5), ...press(-1, 5)], [2, 3, 4, 5, 6, 5, 4, 3, 2, 1]);
  // While playing it starts before the contact with the ball already named, and goes on with the next one at its own contact.
  goToShot(clock, shots[2]);
  close(clock.time, 3.9);
  assert.deepEqual([on(), clock.playing], [3, true]);
  clock.advance(2);
  assert.equal(on(), 3);
  clock.advance(0.4);
  assert.equal(on(), 4);
  // A hand on the timeline names the ball of that time, and starting over names none before the first contact.
  goToShot(clock, shots[4]);
  clock.seek(5);
  assert.equal(on(), 3);
  clock.advance(99);
  clock.play();
  assert.deepEqual([clock.time, on()], [0.4, 0]);
  // A point opened at a ball is on that ball from the first frame.
  const opened = new PlaybackClock(0.4, 11.2, { at: 6.2 - 0.9, toward: 6.2 });
  assert.equal(shotAt(shots, opened.toward), shots[3]);
});

test("a playback covers the point inside its clip, and names the shot whose ball is in play", () => {
  const shots = [{ timeSec: 4 }, { timeSec: 5.2 }, { timeSec: 6.9 }];
  const { start, end } = replayRange({ frames: 901, fps: 60 }, shots);
  close(start, 2.4);
  close(end, 9.1);
  assert.deepEqual(replayRange({ frames: 481, fps: 60 }, [{ timeSec: 0.5 }, { timeSec: 7 }]), { start: 0, end: 8 }, "it never leaves the clip");
  assert.deepEqual(replayRange({ frames: 121, fps: 60 }, []), { start: 0, end: 2 });
  assert.deepEqual([3.9, 4, 5.1999999999, 6, 20].map((time) => shotAt(shots, time)?.timeSec ?? null), [null, 4, 5.2, 5.2, 6.9]);
  assert.deepEqual([clockText(0), clockText(7.44), clockText(59.96), clockText(125.3), clockText(-1)], ["0:00.0", "0:07.4", "1:00.0", "2:05.3", "0:00.0"]);
});

// ---- The ball's path -------------------------------------------------------

test("the pieces of a flight stay apart, as they were measured", () => {
  const segments: ShotTrajectory["segments"] = [[[0, -1, 12, 2.504]], [[0.2, 1, 2, 1.8], [0.7, 3.3, -6.8, 0.0312]]];
  const measured: ShotTrajectory = {
    version: "shot_trajectory.v1", coordinateSystem: "court_pair_a_negative_y", sourceKind: "observed", segments,
    input: { sceneSchemaVersion: 4, sceneSha256: "scene", geometryVersion: "s4", observationSha256: null },
  };
  assert.deepEqual(flightOf(measured), { runs: [[[0, -1, 12, 2.5]], [[0.2, 1, 2, 1.8], [0.7, 3.3, -6.8, 0.03]]], estimated: false });
  assert.equal(flightOf({ ...measured, sourceKind: "estimated" }).estimated, true);
});

test("a path passes through every measured sample and stays between its neighbours", () => {
  const run: FlightPoint[] = [[0, 0, -10, 1], [0.07, 0.1, -8.6, 1.4], [0.14, 0.2, -7.3, 1.6], [0.21, 0.35, -6.1, 1.7], [0.28, 0.35, -6.1, 1.7], [0.35, 0.6, -3.9, 1.5]];
  const curve = flightCurve(run, 6);
  assert.equal(curve.length, (run.length - 1) * 6 + 1);
  run.forEach(([, ...at], i) => assert.deepEqual(curve[i * 6], at));
  for (const point of curve) {
    assert.ok(point.every(Number.isFinite), "a ball at rest has no undefined part");
    assert.ok(point[1] >= -10 - 1e-9 && point[1] <= -3.9 + 1e-9);
  }
  assert.deepEqual(flightCurve([[0, 1, 2, 3]]), [[1, 2, 3]], "a contact alone is a point");
});

// ---- The colours -----------------------------------------------------------

test("the stage draws with the page's own colours", () => {
  const css = readFileSync(new URL("../src/app/globals.css", import.meta.url), "utf8");
  const value = (name: string) => new RegExp(`^\\s*--${name}:\\s*([^;]+);`, "m").exec(css)?.[1];
  const page = {
    background: STAGE.background, primary: STAGE.accent, other: STAGE.other, "court-surface": STAGE.court, "court-apron": STAGE.runOff,
    "side-a": PAIR_COLOR.A, "side-b": PAIR_COLOR.B, "shot-success": OUTCOME_COLOR.success, "shot-miss": OUTCOME_COLOR.miss,
    ...Object.fromEntries(OWN_ERROR_KINDS.map((kind, i) => [`loss-${i + 1}`, ERROR_COLOR[kind]])),
    "depth-1": DEPTH_COLOR.short, "depth-2": DEPTH_COLOR.middle, "depth-3": DEPTH_COLOR.deep,
  };
  for (const [name, color] of Object.entries(page)) assert.equal(value(name), color, `--${name}`);
});

// ---- The scenes of the sections --------------------------------------------

test("every section of every player shows that player's own shots, each in a legend's colour, and says how many it cannot place", () => {
  const seen = new Set<string>();
  for (const page of pages) {
    const hitters = new Map(page.points.flatMap((point) => point.shots.map(({ id, hitterId }) => [id, { hitterId, pointId: point.id }] as const)));
    for (const player of page.players) {
      for (const section of SHOT_SECTIONS) {
        const scene = sectionScene(page, player, section, null);
        if (scene === null) continue;
        const where = `${page.match.id} ${player.id} ${section}`;
        assert.equal(scene.side, player.side);
        assert.equal(new Set(scene.shots.map(({ shotId }) => shotId)).size, scene.shots.length, `${where} draws a shot twice`);
        const counts = new Map(scene.tones.map(({ id, count }) => [id, count]));
        for (const shot of scene.shots) {
          const known = hitters.get(shot.shotId)!;
          assert.equal(shot.pointId, known.pointId, where);
          // Only 「失点のうち自分のミス」 also shows how the others ended a point.
          if (section !== "key-numbers") assert.equal(known.hitterId, player.id, where);
          assert.ok(counts.has(shot.tone), `${where}: ${shot.tone} has no legend`);
        }
        assert.equal([...counts.values()].reduce((sum, count) => sum + count, 0), scene.shots.length, where);
        // The players stand as in a real shot of the scene.
        assert.ok(scene.shots.length > 0 ? hitters.has(scene.stillShotId!) && scene.shots.some(({ shotId }) => shotId === scene.stillShotId) : scene.stillShotId === null, where);
        if (scene.shots.length === 0) assert.match(scene.note ?? "", /ありません|わかりません/);
        seen.add(section);
      }
    }
  }
  assert.deepEqual([...seen].sort(), [...SHOT_SECTIONS].sort());
});

test("a chosen part of a section leaves only its shots on the court", () => {
  let checked = 0;
  for (const page of pages) {
    for (const player of page.players) {
      const { grid, losses, placement } = page.byPlayer[player.id];
      for (const cell of grid!.rows.flatMap(({ cells }) => cells).filter(({ n }) => n > 0)) {
        const scene = sectionScene(page, player, "shots", `${cell.stroke}:${cell.zone}`)!;
        const own = new Set(cell.shots.map(({ shotId }) => shotId));
        assert.ok(scene.shots.every(({ shotId }) => own.has(shotId)));
        assert.equal(scene.zones.filter(({ marked }) => marked).length, 1);
        const missing = cell.n - scene.shots.length;
        assert.equal(/(\d+)本は/.exec(scene.note ?? "")?.[1], missing > 0 ? String(missing) : undefined);
        checked++;
      }
      for (const { kind, pointIds } of losses.kinds) {
        const scene = sectionScene(page, player, "losses", kind)!;
        assert.ok(scene.shots.every(({ pointId, tone }) => pointIds.includes(pointId!) && tone === kind));
      }
      // The spots on the floor are the ones the share counts, whichever reading called them in.
      const deep = sectionScene(page, player, "placement", "deep")!;
      assert.equal(deep.shots.length, placement.depth.deep);
      assert.ok(deep.shots.every(({ landing }) => landing!.call === "in" && Math.abs(landing!.y) > (2 * COURT.halfLength) / 3));
    }
  }
  assert.ok(checked > 20);
});

test("the shots behind a key number add up to it, and the note says how many cannot be drawn", () => {
  const counted = { first_serve_in: "success", serve_points_won: "success", return_miss: "miss", own_error_share: "miss" } as const;
  let whole = 0;
  for (const page of pages) {
    for (const player of page.players) {
      for (const { id } of KEY_NUMBERS) {
        const value = page.byPlayer[player.id].keyNumbers[id];
        if (value === null) continue;
        const scene = sectionScene(page, player, "key-numbers", id)!;
        const where = `${page.match.id} ${player.id} ${id}`;
        const missing = value.n - scene.shots.length;
        assert.equal(/(\d+)本は/.exec(scene.note ?? "")?.[1] ?? "0", String(missing), where);
        // A shot that is not drawn may be of either kind.
        const hits = scene.shots.filter(({ tone }) => tone === counted[id]).length;
        assert.ok(hits <= value.m && value.m - hits <= missing, `${where}: ${hits} of ${value.m}, ${missing} not drawn`);
        whole += Number(missing === 0);
      }
    }
  }
  assert.ok(whole > 20);
});

test("the serves of a side are the ones its numbers count, by the reading the saved cells use", () => {
  let checked = 0;
  for (const page of pages) {
    const rows = new Map(demoServeAnalysis(page.match.id)!.serves.map((row) => [row.shotId, row.practicalPopulation]));
    for (const player of page.players) {
      for (const serveSide of ["deuce", "ad"] as const) {
        const scene = sectionScene(page, player, "serve", serveSide)!;
        const tone = { in: "success", fault: "miss" } as const;
        for (const shot of scene.shots) {
          const counted = rows.get(shot.shotId)!;
          assert.deepEqual([counted.playerId, counted.serveSide], [player.id, serveSide]);
          assert.equal(shot.tone, counted.result === "in" || counted.result === "fault" ? tone[counted.result] : "unknown");
        }
        const firsts = page.byPlayer[player.id].serve.sides[serveSide].firstIn;
        assert.equal(scene.zones.find(({ id }) => id === serveSide)?.marked ?? null, firsts.n > 0 ? true : null);
        checked += scene.shots.length;
      }
    }
  }
  assert.ok(checked > 50);
});

test("the floor of the landing scene is split where the section splits it, on the opponents' half", () => {
  const page = pages[0];
  for (const player of page.players) {
    const scene = sectionScene(page, player, "placement", null)!;
    const toward = player.side === "A" ? 1 : -1;
    assert.deepEqual(scene.zones.map(({ title }) => title), Object.values(DEPTH_LABEL));
    scene.zones.forEach(({ rect }, i) => {
      const ends = [rect.minY * toward, rect.maxY * toward].sort((a, b) => a - b);
      close(ends[0], (i * COURT.halfLength) / 3);
      close(ends[1], ((i + 1) * COURT.halfLength) / 3);
    });
  }
});

test("own errors are named for what is drawn: all of them, or the important ones alone", () => {
  let important = 0;
  for (const page of pages) for (const player of page.players) {
    const all = sectionScene(page, player, "pressure", null)!;
    assert.equal(all.title, "自分のミスで終わった球");
    const loud = all.shots.filter(({ tone, contact }) => tone === "important" && contact !== null);
    // The players stand in one of the shots the section is about.
    if (loud.length > 0) assert.equal(all.shots.find(({ shotId }) => shotId === all.stillShotId)!.tone, "important");
    if (page.byPlayer[player.id].pressure.ownErrors.important.m === 0) continue;
    const scene = sectionScene(page, player, "pressure", "important")!;
    assert.equal(scene.title, "重要ポイントでのミス");
    assert.ok(scene.shots.every(({ tone }) => tone === "important"));
    important++;
  }
  assert.ok(important > 0);
});

test("a ball lies in the lane its course is counted in", () => {
  let checked = 0;
  for (const page of pages) for (const player of page.players) for (const group of page.byPlayer[player.id].formation!.groups) {
    const scene = sectionScene(page, player, "formation", formationKeyText(group.key))!;
    const middle = (id: string) => { const { rect } = scene.zones.find((zone) => zone.id === id)!; return (rect.minX + rect.maxX) / 2; };
    for (const { shotId, course } of group.shots) {
      const landing = scene.shots.find((shot) => shot.shotId === shotId)?.landing;
      if (course.kind !== "landed" || !landing) continue;
      const lane = Math.abs(landing.x) <= 1.83 ? "center" : Math.sign(landing.x) === Math.sign(middle("straight")) ? "straight" : "cross";
      assert.equal(lane, course.lateral, `${page.match.id} ${shotId}`);
      checked++;
    }
  }
  assert.ok(checked > 300);
});

test("the shots of an arrangement are laid over each other, turned as a whole", () => {
  let turned = 0;
  for (const page of pages) {
    for (const player of page.players) {
      for (const group of page.byPlayer[player.id].formation?.groups ?? []) {
        const scene = sectionScene(page, player, "formation", formationKeyText(group.key))!;
        if (/左右をそろえて/.test(scene.note ?? "")) {
          turned++;
          // A turned shot keeps its shape: contact, path and landing move together.
          for (const shot of scene.shots) {
            const flight = page.flights[shot.shotId];
            if (shot.flight && shot.contact) close(Math.abs(shot.flight.runs[0][0][1]), Math.abs(flight.runs[0][0][1]));
          }
        }
        // The three lanes cover the opponents' half once.
        const width = scene.zones.reduce((sum, { rect }) => sum + rect.maxX - rect.minX, 0);
        if (scene.zones.length > 0) close(width, 2 * COURT.doublesHalfWidth, 1e-9);
      }
    }
  }
  assert.ok(turned > 0);
});

test("the typical shot is a real one near the middle of the group, and one that can be replayed", () => {
  const shot = (shotId: string, x: number, landing: [number, number] | null, pointId: string | null = "p"): SceneShot => ({
    shotId, pointId, tone: "success", flight: null, contact: [x, -10, 0.9], landing: landing && { x: landing[0], y: landing[1], call: "in" }, label: shotId,
  });
  const shots = [shot("far", 5, [0, 8]), shot("middle", 1, [1, 8]), shot("near", 0.8, [1.2, 8.2]), shot("short", 1, [1, 2]), shot("unlisted", 1, [1, 8], null), shot("no-landing", 1, null)];
  assert.equal(typicalShot(shots), "middle");
  assert.equal(typicalShot([shots[4]]), null);
  assert.equal(typicalShot([shots[5]]), "no-landing");
  // Where nobody saw the contact, the start of the path stands for it; and any shot is an example of a group of its own.
  const unmet = (shotId: string, x: number): SceneShot => ({ ...shot(shotId, 0, [1, 8]), contact: null, flight: { runs: [[[0, x, -10, 0.9], [0.4, 1, 0, 2]]], estimated: false } });
  assert.equal(typicalShot([shots[0], unmet("path", 1), shots[2]]), "path");
  assert.equal(typicalShot([{ ...unmet("landing", 0), flight: null }]), "landing");
});

test("the page opens on a point the player won themselves, else on the longest rally they played in", () => {
  const page = pages[0];
  for (const player of page.players) {
    const opening = openingPoint(page, player)!;
    assert.ok(opening.point.players.includes(player.id));
    const own = page.points.filter(({ finish }) => finish?.kind === "winner" && finish.by === player.id);
    if (own.length > 0) assert.equal(opening.point.shots.length, Math.max(...own.map(({ shots }) => shots.length)));
  }
  assert.equal(openingPoint(page, null)!.point.shots.length, Math.max(...page.points.map(({ shots }) => shots.length)));
});

// ---- The form studio -------------------------------------------------------

const contact = { ball: [0.8, 0.3, 0.9] as [number, number, number], hips: [1, -10] as [number, number], velocity: [0.6, 0.8] as [number, number] };
const formShot: FormShot = { shotId: "s", pointId: "p", miss: null, values: { height: 0.9, front: 0.3, side: 0.8, speed: 1, trunk: 30, knee: 40 }, contact };
const lengthOf = (points: readonly Vec3[]) => points.slice(1).reduce((sum, point, i) => sum + Math.hypot(...minus(point, points[i])), 0);

test("the line of a measure is as long as the value beside it, on the figure's own side", () => {
  for (const key of ["a", "b"] as const) for (const mirrored of [false, true]) {
    for (const [measure, text] of [["height", "0.90 m"], ["front", "0.30 m"], ["side", "0.80 m"]] as const) {
      const marks = actorMarks(measure, { key, shot: formShot, mirrored }, null);
      const measured = marks.lines.filter(({ kind }) => kind === "measure");
      assert.equal(measured.length, 1);
      close(lengthOf(measured[0].points), formShot.values[measure]!, 0.013, `${measure} ${key} ${mirrored}`);
      assert.equal(marks.label!.text, text);
      const ends = marks.lines.flatMap(({ points }) => points).map(([x]) => x).filter((x) => Math.abs(x) > 0.1);
      assert.ok(ends.every((x) => Math.sign(x) === (mirrored ? -1 : 1)));
    }
    const speed = actorMarks("speed", { key, shot: formShot, mirrored }, null);
    const [from, to] = speed.lines[0].points;
    close((to[1] - from[1]) / (to[0] - from[0]), (0.8 / 0.6) * (mirrored ? -1 : 1), 1e-9, "direction");
  }
  assert.deepEqual(actorMarks("height", { key: "a", shot: { ...formShot, values: {} }, mirrored: false }, null), { lines: [], label: null }, "an unmeasured shot has no line");
  assert.deepEqual(actorMarks("trunk", { key: "a", shot: formShot, mirrored: false }, null), { lines: [], label: null }, "the posture waits for the body");
});

test("the posture is drawn along the body's own joints", () => {
  const joints = new Float32Array(22 * 3);
  const put = (joint: number, at: Vec3) => joints.set(at, joint * 3);
  const lean = Math.PI / 6;
  put(JOINT.leftHip, [-0.1, 0, 0.9]);
  put(JOINT.rightHip, [0.1, 0, 0.9]);
  put(JOINT.leftShoulder, [-0.2, 0.5 * Math.sin(lean), 0.9 + 0.5 * Math.cos(lean)]);
  put(JOINT.rightShoulder, [0.2, 0.5 * Math.sin(lean), 0.9 + 0.5 * Math.cos(lean)]);
  put(JOINT.leftKnee, [-0.1, 0.3, 0.5]);
  put(JOINT.rightKnee, [0.1, 0.1, 0.5]);
  const { lines: [vertical, trunk, arc], label } = actorMarks("trunk", { key: "a", shot: formShot, mirrored: false }, joints);
  const [v, t] = [vertical, trunk].map(({ points: [from, to] }) => minus(to, from));
  close((Math.acos(dot(v, t) / (Math.hypot(...v) * Math.hypot(...t))) * 180) / Math.PI, 30, 1e-4);
  assert.ok(arc.points.every((point) => Math.abs(Math.hypot(...minus(point, vertical.points[0])) - 0.6) < 1e-6), "the arc keeps its distance from the hips");
  assert.equal(label!.text, "30°");
  const knee = actorMarks("knee", { key: "a", shot: formShot, mirrored: false }, joints);
  assert.equal(knee.lines.length, 2);
  assert.deepEqual(knee.label!.at.map((value) => Math.round(value * 1e4) / 1e4), [-0.1, 0.3, 0.5], "the number stands at the front knee");
});

test("the arrows of the hips' speed end inside the picture, as the balls of the other measures do", () => {
  let scenes = 0;
  for (const page of pages) for (const player of page.players) for (const { stroke } of page.byPlayer[player.id].form!.groups) {
    const study = formStudy(page, player, changeFormChoice(changeFormChoice(null, { stroke }), { measure: "speed" }))!;
    if (study.measure !== "speed") continue;
    const scene = formScene(study);
    for (const layout of ["over", "beside"] as const) for (const view of ["angle", "side", "behind"] as const) for (const aspect of [1.05, 1.9]) {
      const seen = scene.actors.map(({ key, mirrored }, i) => {
        const [dx, dy] = actorOffset(layout, view, scene.contactSide, key);
        const ends = [study.a, study.b!][i].shots.map((shot) => actorMarks("speed", { key, shot, mirrored }, null).label).filter((label) => label !== null);
        return ends.map(({ at: [x, y, z] }) => Math.max(...seenAt(formView(scene, view, layout), aspect, undefined, [x + dx, y + dy, z]).map(Math.abs)) <= 1 + 1e-6);
      });
      for (const inside of seen) assert.ok(inside.filter(Boolean).length >= inside.length * 0.6, `${player.name} ${stroke} ${layout} ${view}: ${inside.filter(Boolean).length} of ${inside.length}`);
    }
    scenes++;
  }
  assert.ok(scenes > 0);
});

test("a left-hander is turned to the right-hander's side, said so, and figures side by side stand apart in every view", () => {
  let turned = 0;
  for (const page of pages) {
    for (const player of page.players) {
      for (const { stroke } of page.byPlayer[player.id].form!.groups) {
        for (const target of formStudy(page, player, changeFormChoice(null, { stroke }))!.targets) {
          const scene = formScene(formStudy(page, player, changeFormChoice(changeFormChoice(null, { stroke }), { target: target.id }))!);
          const [a, b] = scene.actors;
          assert.equal(a.mirrored, false, "the player stands as they played");
          assert.equal(/左右反転/.test(scene.note ?? ""), b.mirrored);
          turned += Number(b.mirrored);
          for (const { cloud } of scene.actors) {
            const most = cloud.filter(({ at }) => Math.sign(at[0]) === scene.contactSide).length;
            assert.ok(cloud.length === 0 || most >= cloud.length / 2, "both sets are met on the same side");
          }
          for (const view of ["angle", "side", "behind", "top"] as const) {
            const { right } = viewAxes(formView(scene, view, "beside"));
            const at = (key: "a" | "b") => dot([...actorOffset("beside", view, scene.contactSide, key), 0], right);
            assert.ok(at("b") - at("a") > 1.5, `${view}: the first set stands on the left`);
          }
        }
      }
    }
  }
  assert.ok(turned > 0);
});
