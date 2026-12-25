import { readBodyRig } from "@/lib/motion/rig-file";

let drawable: boolean | null = null;

/** Asks for a drawing context, which is released at once. */
function probe(): boolean {
  try {
    const gl = document.createElement("canvas").getContext("webgl2");
    gl?.getExtension("WEBGL_lose_context")?.loseContext();
    return gl !== null;
  } catch {
    return false;
  }
}

/**
 * Whether the browser can draw 3D. The first question of a visit starts the
 * browser's graphics and may hold the page for half a second; the answer is
 * kept, and asked for `again` only after the 3D has failed.
 */
export function canDraw3D(again = false): boolean {
  if (drawable === null || again) drawable = probe();
  return drawable;
}

/** Runs once the browser has drawn the page as it is now, so that the text does not wait for it. The result calls it off. */
export function afterPaint(run: () => void): () => void {
  let timer: ReturnType<typeof setTimeout> | undefined;
  const frame = requestAnimationFrame(() => {
    timer = setTimeout(run);
  });
  return () => {
    cancelAnimationFrame(frame);
    clearTimeout(timer);
  };
}

/** The part of the page that draws in 3D, in a file of its own so that the first view does not carry three.js. */
export const importStageWorld = () => import("./three/stage-world");

/**
 * Gets what every stage needs while the match itself is still being read: the
 * 3D code, the figure and the browser's graphics. A failure is left to the
 * stage, which asks for the same things again and says what is missing.
 */
export function prepareStage(): (() => void) | undefined {
  if (typeof WebGL2RenderingContext === "undefined") return;
  const ignore = () => {};
  importStageWorld().catch(ignore);
  readBodyRig().catch(ignore);
  return afterPaint(canDraw3D);
}
