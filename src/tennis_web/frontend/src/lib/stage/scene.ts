/**
 * What the stage shows, as plain data: the 3D stage, its 2D stand-in and the
 * tests all read the same scene. Positions are in the court frame.
 */
import type { LandingCall, SideId } from "@/lib/contract/types";

import { bodyBox, type Box, boxCorners, type StageView, standingView, type Vec3, type ViewId } from "./camera";
import type { Flight } from "./flight";

export interface SceneTone {
  id: string;
  label: string;
  color: string;
  /** How many shots have this tone, as written in the legend. */
  count: number;
  /** The ordinary shots behind the ones the section is about: their lines are faint. */
  quiet?: boolean;
}

/** One shot of a scene: its path, where it was met and where it landed, as far as each is known. */
export interface SceneShot {
  shotId: string;
  /** Null when the shot belongs to no listed point, so there is nothing to replay. */
  pointId: string | null;
  tone: string;
  flight: Flight | null;
  contact: Vec3 | null;
  landing: { x: number; y: number; call: LandingCall } | null;
  /** One line about the shot, e.g. "フォア 92 km/h ネット". */
  label: string;
}

/** A tinted part of the floor with its number. */
export interface FloorZone {
  id: string;
  rect: { minX: number; maxX: number; minY: number; maxY: number };
  color: string;
  /** 0 to 1. */
  strength: number;
  title: string;
  value: string;
  /** The place on the ground its number is centred on. */
  at: readonly [x: number, y: number];
  /** The part the person chose. */
  marked: boolean;
}

export interface ShotScene {
  /** Changes when the stage should start over (camera, reveal). */
  id: string;
  title: string;
  /** What is left out or how to read it, in one short line. */
  note: string | null;
  /** The end the camera stands behind: the pair of the shown player. */
  side: SideId;
  view: ViewId;
  /** Null shows the whole court. */
  box: Box | null;
  /** The scene is about the far ground, so the camera stands higher. */
  raised: boolean;
  tones: SceneTone[];
  shots: SceneShot[];
  zones: FloorZone[];
  /** Draw where the ball was met, with its height, instead of where it landed. */
  marks: "landing" | "contact";
  /** The shot whose players stand on the court; the stage shows them at its contact. */
  stillShotId: string | null;
}

/** Where a ball was met: as it was measured, else where its path starts. */
export function metAt({ contact, flight }: SceneShot): Vec3 | null {
  const start = flight?.runs[0]?.[0];
  return contact ?? (start ? [start[1], start[2], start[3]] : null);
}

/** A standing view of a scene: its part of the court, and the whole player of the still, who may have run far outside the lines. */
export function sceneView({ side, box, raised, shots, stillShotId }: ShotScene, id: ViewId): StageView {
  const view = standingView(id, side, box ?? undefined, raised);
  const still = shots.find(({ shotId }) => shotId === stillShotId);
  const met = still ? metAt(still) : null;
  return met === null ? view : { ...view, subject: [...view.subject, ...boxCorners(bodyBox([met[0], met[1]]))] };
}

/**
 * The shot nearest to the others in where it was met and where it went: a real
 * example of the group, never an average. Only shots that can be replayed count.
 */
export function typicalShot(shots: readonly SceneShot[]): string | null {
  const replayable = shots.filter(({ pointId }) => pointId !== null);
  const features = replayable.flatMap((shot) => {
    const met = metAt(shot);
    return met === null ? [] : [{ shotId: shot.shotId, at: [met[0], met[1], met[2] * 2, ...(shot.landing ? [shot.landing.x, shot.landing.y] : [])] }];
  });
  // With nothing to compare them by, one is as good an example as another.
  if (features.length === 0) return replayable[0]?.shotId ?? null;
  const whole = features.filter(({ at }) => at.length === 5);
  const compared = whole.length > 0 ? whole : features;
  const middle = compared[0].at.map((_, k) => {
    const values = compared.map(({ at }) => at[k]).sort((a, b) => a - b);
    return values[values.length >> 1];
  });
  let best = compared[0];
  let nearest = Infinity;
  for (const candidate of compared) {
    const distance = Math.hypot(...candidate.at.map((value, k) => value - middle[k]));
    if (distance < nearest) [nearest, best] = [distance, candidate];
  }
  return best.shotId;
}
