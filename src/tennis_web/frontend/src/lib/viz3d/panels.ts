import type { CourtVec3 } from "./coords";

/** Panels drawn side by side with one shared camera (synchronised views). */
export interface PanelLayout {
  cols: number;
  rows: number;
  gapPx: number;
}

/** Pixels between panels. */
export const PANEL_GAP_PX = 6;

/** The serve display's 2 × 2 grid (deuce/ad × won/lost). */
export const SERVE_PANELS: PanelLayout = { cols: 2, rows: 2, gapPx: PANEL_GAP_PX };

/** Position groups in one row; one group needs no panels. */
export function positionPanelLayout(groups: number): PanelLayout | null {
  return groups > 1 ? { cols: groups, rows: 1, gapPx: PANEL_GAP_PX } : null;
}

/** Pose panels: one row on a wide screen (and for two), else two columns; one panel needs no layout. */
export function posePanelLayout(panels: number, wide: boolean): PanelLayout | null {
  if (panels <= 1) return null;
  const cols = panels <= 2 || wide ? panels : 2;
  return { cols, rows: Math.ceil(panels / cols), gapPx: PANEL_GAP_PX };
}

export function panelRect(layout: PanelLayout, width: number, height: number, index: number) {
  const w = (width - layout.gapPx * (layout.cols - 1)) / layout.cols;
  const h = (height - layout.gapPx * (layout.rows - 1)) / layout.rows;
  const col = index % layout.cols;
  const row = Math.floor(index / layout.cols);
  return { x: col * (w + layout.gapPx), y: row * (h + layout.gapPx), w, h };
}

/** The aspect the camera frames for: a panel's (all panels are the same size), or the whole canvas's. */
export function framingAspect(layout: PanelLayout | null, width: number, height: number): number {
  const r = layout ? panelRect(layout, width, height, 0) : { w: width, h: height };
  return r.w / Math.max(1, r.h);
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
