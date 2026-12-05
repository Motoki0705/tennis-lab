/**
 * One clock drives both halves so their tempo matches.
 *
 * `elapsed` advances by the frame delta (capped, so a background tab does not
 * jump ahead). With reduced motion the stage renders a single composed frame
 * at `STILL_ELAPSED` instead.
 */
export interface StageClock {
  elapsed: number;
  /** Seconds of ribbon motion. */
  ribbonTime: number;
  /** Seconds of rally playback (scene time, before looping). */
  rallyTime: number;
}

/** Rally playback relative to real time: a slow, calm replay. */
export const RALLY_SPEED = 0.5;
const RIBBON_SPEED = 0.55;
const MAX_STEP = 1 / 20;
export const STILL_ELAPSED = 6.4;

export function createClock(): StageClock {
  return { elapsed: 0, ribbonTime: 0, rallyTime: 0 };
}

export function setClock(clock: StageClock, elapsed: number): void {
  clock.elapsed = elapsed;
  clock.ribbonTime = elapsed * RIBBON_SPEED;
  clock.rallyTime = elapsed * RALLY_SPEED;
}

export function advanceClock(clock: StageClock, delta: number): void {
  setClock(clock, clock.elapsed + Math.min(Math.max(delta, 0), MAX_STEP));
}

/** Fractional scene frame at a playback time, looping over [0, frameCount - 1). */
export function loopFrame(frameCount: number, fps: number, rallyTime: number): number {
  const duration = (frameCount - 1) / fps;
  const t = ((rallyTime % duration) + duration) % duration;
  return t * fps;
}
