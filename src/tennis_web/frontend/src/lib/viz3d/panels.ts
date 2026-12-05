import type { CourtVec3 } from "./coords";

/** Panels drawn side by side with one shared camera (synchronised views). */
export interface PanelLayout {
  cols: number;
  rows: number;
  gapPx: number;
}

export function panelRect(layout: PanelLayout, width: number, height: number, index: number) {
  const w = (width - layout.gapPx * (layout.cols - 1)) / layout.cols;
  const h = (height - layout.gapPx * (layout.rows - 1)) / layout.rows;
  const col = index % layout.cols;
  const row = Math.floor(index / layout.cols);
  return { x: col * (w + layout.gapPx), y: row * (h + layout.gapPx), w, h };
}

/**
 * Where one panel's camera stands relative to the shared camera: moved from
 * `from` to `to` on the ground, and turned half a circle about the vertical
 * when `turn` (a player at the other end, seen from the same side of them).
 */
export interface PanelView {
  from: CourtVec3;
  to: CourtVec3;
  turn: boolean;
}

/** A point of the shared camera (its position or target) as this panel sees it. */
export function panelPoint(view: PanelView, p: CourtVec3): CourtVec3 {
  const dx = p[0] - view.from[0];
  const dy = p[1] - view.from[1];
  return view.turn ? [view.to[0] - dx, view.to[1] - dy, p[2]] : [view.to[0] + dx, view.to[1] + dy, p[2]];
}
