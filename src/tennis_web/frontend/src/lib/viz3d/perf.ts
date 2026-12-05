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
