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

/** Counts by label, in first-seen order (e.g. the problems of the items a view does not draw). */
export function countByReason(reasons: readonly string[]): MissingCount[] {
  const counts = new Map<string, number>();
  for (const reason of reasons) counts.set(reason, (counts.get(reason) ?? 0) + 1);
  return [...counts].map(([reason, count]) => ({ reason, count }));
}
