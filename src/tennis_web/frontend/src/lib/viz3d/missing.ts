/**
 * Items the backend counted but could not give a drawable value for, by the
 * backend's reason (e.g. `trajectoryMissingReason`). Views show these counts
 * next to the drawing instead of leaving the items out silently.
 */
export interface MissingCount {
  reason: string;
  count: number;
}

export function totalMissing(missing: readonly MissingCount[]): number {
  return missing.reduce((sum, m) => sum + m.count, 0);
}
