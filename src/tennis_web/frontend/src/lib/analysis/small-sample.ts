/**
 * How a share is written for players. Below `SMALL_SAMPLE` a percentage
 * suggests more certainty than a handful of shots carries, so the count is
 * written instead ("8本中3本"). Nothing is shown for an empty population.
 */

/** Smallest population written as a percentage. */
export const SMALL_SAMPLE = 10;

/** 本 for shots and serves, 点 for points. */
export type CountUnit = "本" | "点";

/** `m` of `n` items, e.g. 3 misses of 8 forehands. */
export interface Share {
  n: number;
  m: number;
}

export type ShareText =
  | { kind: "percent"; text: string; value: number }
  | { kind: "count"; text: string };

function checkShare({ n, m }: Share): void {
  if (!Number.isInteger(n) || !Number.isInteger(m) || n < 0 || m < 0 || m > n) {
    throw new Error(`Invalid share ${m} of ${n}.`);
  }
}

/** The ratio when the population is large enough to show one, otherwise null. */
export function shareRatio(share: Share): number | null {
  checkShare(share);
  return share.n >= SMALL_SAMPLE ? share.m / share.n : null;
}

/** "34%" from ten items on, "8本中3本" below, null for none. */
export function shareText(share: Share, unit: CountUnit): ShareText | null {
  checkShare(share);
  if (share.n === 0) return null;
  if (share.n < SMALL_SAMPLE) return { kind: "count", text: `${share.n}${unit}中${share.m}${unit}` };
  const value = share.m / share.n;
  return { kind: "percent", text: `${Math.round(value * 100)}%`, value };
}

/** The population written out, e.g. "35本". */
export function countText(n: number, unit: CountUnit): string {
  return `${n}${unit}`;
}

/** `a` is at least `points` percentage points above `b`, compared in integers so a boundary is exact. */
export function pointsAbove(a: Share, b: Share, points: number): boolean {
  return 100 * (a.m * b.n - b.m * a.n) >= points * a.n * b.n;
}
