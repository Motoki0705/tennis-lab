/**
 * Where the two halves of the hero sit on screen.
 *
 * Wide screens put the geometric ribbon on the left and the rally on the
 * right. Narrow (phone) screens stack them: the rally above, the ribbon below
 * the heading. Each scene keeps its own camera; `center*` is where that
 * camera's optical axis lands, in CSS pixels from the top-left corner.
 */
export interface SceneSlot {
  centerX: number;
  centerY: number;
  /** Screen-space fade as [dirX, dirY, start, end] on coordinates in [0, 1] (y up). */
  fade: [number, number, number, number];
}

export interface StageLayout {
  narrow: boolean;
  ribbon: SceneSlot;
  rally: SceneSlot & {
    /** Share of the viewport width the court's projected extent may take. */
    widthShare: number;
    /** Share of the viewport height the court's projected extent may take. */
    heightShare: number;
    /** Base azimuth of the orbit, degrees from behind the near baseline. */
    azimuthDeg: number;
  };
}

export const NARROW_MAX_WIDTH = 768;

export function stageLayout(width: number, height: number): StageLayout {
  if (!(width > 0 && height > 0)) throw new Error(`Stage size must be positive, got ${width}x${height}.`);
  const narrow = width < NARROW_MAX_WIDTH || width / height < 0.9;
  if (narrow) {
    return {
      narrow,
      ribbon: { centerX: width * 0.5, centerY: height * 0.74, fade: [0, -1, -0.62, -0.4] },
      rally: {
        centerX: width * 0.5,
        centerY: height * 0.31,
        fade: [0, 1, 0.34, 0.56],
        widthShare: 1.3,
        heightShare: 0.5,
        azimuthDeg: 34,
      },
    };
  }
  return {
    narrow,
    ribbon: { centerX: width * 0.24, centerY: height * 0.52, fade: [-1, 0, -0.54, -0.34] },
    rally: {
      centerX: width * 0.685,
      centerY: height * 0.5,
      fade: [1, 0, 0.36, 0.52],
      widthShare: 0.8,
      heightShare: 0.9,
      azimuthDeg: 64,
    },
  };
}

/**
 * Camera distance at which an object of the given horizontal and vertical
 * extent (metres, as seen by the camera) fits the requested viewport shares.
 */
export function fitDistance(
  extentX: number,
  extentY: number,
  verticalFovDeg: number,
  aspect: number,
  widthShare: number,
  heightShare: number,
): number {
  const tanV = Math.tan((verticalFovDeg * Math.PI) / 360);
  const tanH = tanV * aspect;
  return Math.max(extentX / (2 * tanH * widthShare), extentY / (2 * tanV * heightShare));
}
