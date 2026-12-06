/** Step through a list with wrap-around; used by the "前へ・次へ" buttons. */
export function stepId(ids: readonly string[], current: string | null, delta: -1 | 1): string | null {
  if (ids.length === 0) return null;
  const at = current === null ? -1 : ids.indexOf(current);
  if (at < 0) return delta === 1 ? ids[0] : ids[ids.length - 1];
  return ids[(at + delta + ids.length) % ids.length];
}
