/** Frame timing summary for the performance readout and the browser tests. */
export interface FrameSummary {
  frames: number;
  /** Frames per second over the measured span. */
  fps: number;
  /** Frame interval percentiles, milliseconds. */
  p50Ms: number;
  p95Ms: number;
  maxMs: number;
}

export function summarizeFrames(intervalsMs: readonly number[]): FrameSummary | null {
  const valid = intervalsMs.filter((v) => Number.isFinite(v) && v > 0);
  if (valid.length === 0) return null;
  const sorted = [...valid].sort((a, b) => a - b);
  const total = valid.reduce((sum, v) => sum + v, 0);
  const pick = (q: number) => sorted[Math.min(sorted.length - 1, Math.max(0, Math.ceil(q * sorted.length) - 1))];
  return {
    frames: valid.length,
    fps: (1000 * valid.length) / total,
    p50Ms: pick(0.5),
    p95Ms: pick(0.95),
    maxMs: sorted[sorted.length - 1],
  };
}

/**
 * Measures the frames of a fixed span of animation. Drawing is on demand, so
 * before the first frame after `start` the page may have been idle for any
 * time: that wait is never counted. Time is the sum of the intervals between
 * frames that follow the first one.
 */
export class FrameMeter {
  private last: number | null = null;
  private elapsedMs = 0;
  private readonly intervals: number[] = [];

  constructor(readonly durationMs: number) {
    if (!(durationMs > 0)) throw new Error("durationMs must be positive");
  }

  /**
   * Records a frame drawn at `nowMs`. Returns how far (seconds) the measured
   * animation advances in this frame, and whether the span is complete.
   */
  tick(nowMs: number): { stepSec: number; done: boolean } {
    if (this.last === null) {
      this.last = nowMs;
      return { stepSec: 0, done: false };
    }
    const interval = Math.max(0, nowMs - this.last);
    this.last = nowMs;
    this.intervals.push(interval);
    this.elapsedMs += interval;
    return { stepSec: interval / 1000, done: this.elapsedMs >= this.durationMs };
  }

  summary(): FrameSummary | null {
    return summarizeFrames(this.intervals);
  }
}
