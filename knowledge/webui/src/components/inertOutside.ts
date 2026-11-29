/**
 * Make everything outside `keep` inert (out of the tab order, unclickable and
 * hidden from assistive technology), as a modal dialog does: every sibling of
 * the kept elements and of their ancestors up to `<body>`. Returns the undo,
 * which restores only the elements this call made inert.
 */
export function inertOutside(keep: Element[]): () => void {
  const kept = new Set<Element>();
  for (const el of keep) {
    let at: Element | null = el;
    while (at && at !== document.body) {
      kept.add(at);
      at = at.parentElement;
    }
  }
  const changed: HTMLElement[] = [];
  for (const el of kept)
    for (const sibling of el.parentElement?.children ?? []) {
      if (kept.has(sibling) || !(sibling instanceof HTMLElement)) continue;
      if (sibling.inert) continue;
      sibling.inert = true;
      changed.push(sibling);
    }
  return () => {
    for (const el of changed) el.inert = false;
  };
}
