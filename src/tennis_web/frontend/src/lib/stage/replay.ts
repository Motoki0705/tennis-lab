/** How a point is played back: its time range, which shot is on at a time, and the way to a shot. */
import type { ShotView } from "@/lib/analysis/page-model";

import type { PlaybackClock } from "./clock";

type TimedShot = Pick<ShotView, "timeSec">;

/** Seconds shown before the first contact, after the last one, and before a chosen shot. */
const REPLAY_LEAD_SEC = 1.6;
const REPLAY_TAIL_SEC = 2.2;
export const SHOT_LEAD_SEC = 0.9;

/** The played part of a clip: a clip starts and ends well outside its point. */
export function replayRange(clip: { frames: number; fps: number }, shots: readonly TimedShot[]): { start: number; end: number } {
  const whole = (clip.frames - 1) / clip.fps;
  if (shots.length === 0) return { start: 0, end: whole };
  const start = Math.min(Math.max(0, shots[0].timeSec - REPLAY_LEAD_SEC), whole);
  const end = Math.min(whole, Math.max(...shots.map(({ timeSec }) => timeSec)) + REPLAY_TAIL_SEC);
  return end > start ? { start, end } : { start: 0, end: whole };
}

/** The shot whose ball is in play: the last one met by this time; before the first contact there is none. */
export function shotAt<T extends TimedShot>(shots: readonly T[], time: number): T | null {
  return shots.findLast(({ timeSec }) => timeSec <= time + 1e-6) ?? null;
}

/** Goes to a shot: to its contact, or while the point plays to a moment before it. */
export function goToShot(clock: PlaybackClock, { timeSec }: TimedShot) {
  clock.seek(timeSec - (clock.playing ? SHOT_LEAD_SEC : 0), timeSec);
}

/** Seconds as "0:07.4". */
export function clockText(seconds: number): string {
  const tenths = Math.max(0, Math.round(seconds * 10));
  return `${Math.floor(tenths / 600)}:${String(Math.floor(tenths / 10) % 60).padStart(2, "0")}.${tenths % 10}`;
}
