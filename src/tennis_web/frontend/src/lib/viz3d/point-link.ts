/**
 * The point an item belongs to. The parts link to the point's page, which
 * plays its video when there is one; the label says beforehand whether it does.
 */
export interface PointLink {
  pointId: string;
  /** A video clip exists for the point (`media.videoAvailable` of the API). */
  hasVideo: boolean;
}

export function pointLink(point: { id: string; media: { videoAvailable: boolean } }): PointLink {
  return { pointId: point.id, hasVideo: point.media.videoAvailable };
}
