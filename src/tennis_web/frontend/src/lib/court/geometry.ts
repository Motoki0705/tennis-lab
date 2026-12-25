/** Soft tennis court dimensions in metres (JSTA). */
export const COURT = {
  halfLength: 11.885,
  doublesHalfWidth: 5.485,
  singlesHalfWidth: 4.115,
  serviceLineFromNet: 6.4,
  /** Margin drawn around the court so out-balls stay visible. */
  apron: { side: 2.2, end: 3.2 },
} as const;

/** A ground rectangle in court metres. */
export interface GroundRect {
  minX: number;
  maxX: number;
  minY: number;
  maxY: number;
}

/** The court and its margin: what a drawing of the whole court shows. */
export const COURT_GROUND: GroundRect = {
  minX: -COURT.doublesHalfWidth - COURT.apron.side, maxX: COURT.doublesHalfWidth + COURT.apron.side,
  minY: -COURT.halfLength - COURT.apron.end, maxY: COURT.halfLength + COURT.apron.end,
};

export type DepthZone = "short" | "middle" | "deep";

/** Distance from the net divided into thirds of a half court. */
export function depthZone(yAbs: number): DepthZone {
  const third = COURT.halfLength / 3;
  if (yAbs < third) return "short";
  if (yAbs < 2 * third) return "middle";
  return "deep";
}

export const DEPTH_LABEL: Record<DepthZone, string> = {
  short: "ネット寄り",
  middle: "中間",
  deep: "ベースライン寄り",
};

/**
 * Turns a court position so `side` hits up the screen. Side A already hits
 * towards +y; side B's positions are rotated by 180 degrees.
 */
export function facingUp(side: "A" | "B", x: number, y: number): { x: number; y: number } {
  return side === "A" ? { x, y } : { x: -x, y: -y };
}
