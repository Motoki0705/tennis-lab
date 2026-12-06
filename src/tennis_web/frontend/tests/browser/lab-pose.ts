/**
 * Facts of the pose lab's synthetic swings (`src/lib/viz3d/synthetic/lab.ts`)
 * the browser tests step through. The time slider steps by frame.
 */

/** The slider value of a time in the `same_spot` and `across_ends` swings (30 fps from -0.6 s). */
export function labStep(seconds: number): string {
  return String(Math.round((seconds + 0.6) * 30));
}

/**
 * Stepping back from the contact (frame 36) through the `lone_frame` swing
 * (`LONE_FRAME`: 60 fps from -0.6 s, frames 32 and 34 lost, frame 33 only the
 * right wrist), one arrow key press per frame.
 */
export const LONE_FRAME_WALK = [
  { frame: 35, time: "-0.017 秒", joints: 17 },
  { frame: 34, time: "-0.033 秒", joints: 0 },
  { frame: 33, time: "-0.050 秒", joints: 1 },
  { frame: 32, time: "-0.067 秒", joints: 0 },
  { frame: 31, time: "-0.083 秒", joints: 17 },
] as const;
export const LONE_FRAME_START = { frame: 36, time: "+0.000 秒" } as const;
