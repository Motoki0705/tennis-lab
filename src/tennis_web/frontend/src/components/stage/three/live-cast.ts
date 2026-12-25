import type { Vec3 } from "@/lib/stage/camera";

/**
 * Where the players and the ball are in the frame being drawn. The replay
 * rewrites it every frame, and the camera of the same frame reads it, so none
 * of it goes through React.
 */
export class LiveCast {
  /** Head and ground position of each player on the court now, by player. */
  readonly players = new Map<string, { head: Vec3; ground: [number, number] }>();
  private seen: Vec3 | null = null;

  /** Null while the ball is out of sight. */
  get ball(): Vec3 | null {
    return this.seen;
  }

  moveBall(to: Vec3 | null) {
    this.seen = to;
  }

  clear() {
    this.players.clear();
    this.seen = null;
  }
}
