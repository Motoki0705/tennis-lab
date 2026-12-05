import { type CDPSession, expect, type Page, test } from "@playwright/test";

/**
 * The 3D controls under the development server (`next dev`): React's Strict
 * Mode mounts, unmounts and mounts again, and runs state initialisers twice,
 * so DOM listeners that are not tied to one effect pile up or outlive the
 * view. OrbitControls' listeners are told apart from the others by the script
 * they come from (the canvas's wheel listener is only OrbitControls').
 */

interface Listener {
  type: string;
  useCapture: boolean;
  scriptId: string;
}

async function listenersOf(cdp: CDPSession, expression: string): Promise<Listener[]> {
  const { result } = await cdp.send("Runtime.evaluate", { expression });
  if (!result.objectId) throw new Error(`${expression} is not an object`);
  const { listeners } = await cdp.send("DOMDebugger.getEventListeners", { objectId: result.objectId });
  return listeners;
}

/** Listeners of `type` on each canvas of the page, from OrbitControls' script. */
async function canvasListeners(cdp: CDPSession, page: Page, script: string, types: readonly string[]) {
  const count = await page.locator("canvas").count();
  const out: number[] = [];
  for (let i = 0; i < count; i++) {
    const listeners = await listenersOf(cdp, `document.querySelectorAll("canvas")[${i}]`);
    out.push(listeners.filter((l) => l.scriptId === script && types.includes(l.type)).length);
  }
  return out;
}

const ORBIT_CANVAS_EVENTS = ["pointerdown", "pointercancel", "contextmenu", "wheel"] as const;

test("orbit controls: one set of listeners per view, the page scrolls until the view is clicked, nothing stays after unmount", async ({ page }) => {
  test.setTimeout(120_000);
  const errors: string[] = [];
  page.on("pageerror", (e) => errors.push(String(e)));
  // The first request compiles the page.
  await page.goto("/dev/viz/positions", { timeout: 90_000 });
  const frame = page.getByTestId("viz-frame").first();
  await expect(frame).toHaveAttribute("data-viz-phase", "ready", { timeout: 60_000 });
  const cdp = await page.context().newCDPSession(page);

  // Exactly one OrbitControls is connected to the canvas (Strict Mode's second initialiser connected another).
  await page.evaluate(() => {
    (window as unknown as { __oldCanvas: Element }).__oldCanvas = document.querySelector("canvas")!;
  });
  const wheel = (await listenersOf(cdp, "window.__oldCanvas")).filter((l) => l.type === "wheel");
  expect(wheel).toHaveLength(1);
  const script = wheel[0].scriptId;
  const keyCaptures = async () => (await listenersOf(cdp, "document")).filter((l) => l.scriptId === script && l.type === "keydown" && l.useCapture).length;
  expect(await canvasListeners(cdp, page, script, ORBIT_CANVAS_EVENTS)).toEqual([4]);
  expect(await keyCaptures()).toBe(1);

  // Before the view is clicked, the wheel scrolls the page (nothing calls preventDefault).
  await page.evaluate(() => {
    const spacer = document.createElement("div");
    spacer.style.height = "4000px";
    document.body.append(spacer);
    const w = window as unknown as { __wheels: boolean[] };
    w.__wheels = [];
    window.addEventListener("wheel", (e) => w.__wheels.push(e.defaultPrevented), { passive: false });
  });
  const host = page.getByTestId("viz-canvas-host").first();
  /** Brings the canvas near the top of the screen and puts the pointer over it. */
  const pointAtCanvas = async () => {
    await host.evaluate((el) => window.scrollTo(0, el.getBoundingClientRect().top + window.scrollY - 80));
    const box = (await host.boundingBox())!;
    await page.mouse.move(box.x + box.width / 2, box.y + Math.min(150, box.height / 2));
  };
  await pointAtCanvas();
  const before = await page.evaluate(() => window.scrollY);
  await page.mouse.wheel(0, 300);
  await expect.poll(() => page.evaluate(() => window.scrollY)).toBeGreaterThan(before);
  expect(await page.evaluate(() => (window as unknown as { __wheels: boolean[] }).__wheels)).toEqual([false]);

  // After a click the wheel zooms the view instead (the controls are attached, not just harmless).
  await pointAtCanvas();
  await page.mouse.down();
  await page.mouse.up();
  const atZoom = await page.evaluate(() => window.scrollY);
  await page.mouse.wheel(0, 120);
  await expect.poll(() => page.evaluate(() => (window as unknown as { __wheels: boolean[] }).__wheels.length)).toBe(2);
  expect(await page.evaluate(() => (window as unknown as { __wheels: boolean[] }).__wheels[1])).toBe(true);
  expect(await page.evaluate(() => window.scrollY)).toBe(atZoom);

  // Leave the page (client-side): the old view unmounts and takes every listener with it.
  await page.evaluate(() => window.scrollTo(0, 0));
  await page.getByRole("link", { name: "軌道" }).click();
  await page.waitForURL(/\/dev\/viz\/trajectories$/);
  // The old page stays in the document, hidden; wait for the new page's own view.
  const next = page.getByRole("region", { name: "ボールの軌道" }).getByTestId("viz-frame").first();
  await expect(next).toHaveAttribute("data-viz-phase", "ready", { timeout: 60_000 });
  const old = (await listenersOf(cdp, "window.__oldCanvas")).filter((l) => l.scriptId === script && ORBIT_CANVAS_EVENTS.includes(l.type as never));
  expect(old).toHaveLength(0);
  // What remains belongs to the views now mounted: one set per canvas that has controls, and one key capture each.
  const perCanvas = await canvasListeners(cdp, page, script, ORBIT_CANVAS_EVENTS);
  const live = perCanvas.filter((n) => n > 0);
  expect(live.length).toBeGreaterThan(0);
  for (const n of live) expect(n).toBe(4);
  expect(await keyCaptures()).toBe(live.length);
  expect(errors).toEqual([]);
});
