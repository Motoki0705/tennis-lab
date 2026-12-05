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

/** A benchmark's frames, and how often drawing stopped during it (that time is not in the frames). */
export interface BenchmarkSummary extends FrameSummary {
  pauses: number;
}

/**
 * Measures the frames of a fixed span of animation. Drawing is on demand and
 * stops while the canvas is off screen or the tab is hidden, so a frame may
 * follow any idle time: the wait before the first frame is never counted, and
 * between `pause()` (drawing stopped) and `resume()` no frame is counted (a
 * frame already on its way when drawing stopped included); counting starts
 * again from the first frame after `resume()`. Time is the sum of the
 * intervals between frames drawn one after another.
 */
export class FrameMeter {
  private last: number | null = null;
  private paused = false;
  private elapsedMs = 0;
  private pauses = 0;
  private readonly intervals: number[] = [];

  constructor(readonly durationMs: number) {
    if (!(durationMs > 0)) throw new Error("durationMs must be positive");
  }

  /**
   * Records a frame drawn at `nowMs`. Returns how far (seconds) the measured
   * animation advances in this frame, and whether the span is complete.
   */
  tick(nowMs: number): { stepSec: number; done: boolean } {
    if (this.paused) return { stepSec: 0, done: false };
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

  /**
   * Drawing stopped (the canvas left the screen, the tab was hidden): frames
   * are ignored until `resume()`. Counted when the measurement had started.
   */
  pause() {
    if (this.paused) return;
    if (this.last !== null || this.intervals.length > 0) this.pauses += 1;
    this.paused = true;
    this.last = null;
  }

  /** Drawing goes on: the next frame starts a new run instead of closing an interval over the stop. */
  resume() {
    this.paused = false;
    this.last = null;
  }

  summary(): BenchmarkSummary | null {
    const frames = summarizeFrames(this.intervals);
    return frames ? { ...frames, pauses: this.pauses } : null;
  }
}
