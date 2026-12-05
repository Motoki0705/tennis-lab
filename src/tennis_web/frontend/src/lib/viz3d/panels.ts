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
