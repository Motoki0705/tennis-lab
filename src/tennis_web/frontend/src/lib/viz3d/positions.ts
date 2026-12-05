/**
 * Player positions on the ground (court frame, `coords.ts`) and the density
 * drawn from them. The density is a display aid that shows where positions
 * gather; it is not a statistic and the views say so with the sample count.
 */
import type { SideId } from "@/lib/contract/types";

import { STAGE_EXTENT } from "./coords";
import type { PointLink } from "./point-link";

export interface PositionSample {
  id: string;
  side: SideId;
  playerId: string;
  x: number;
  y: number;
  /** `estimated` positions are drawn hollow so they never rely on colour alone. */
  quality: "observed" | "estimated";
  /** Comparison group chosen by the caller, e.g. "won" / "lost". */
  group: string;
  label: string;
  point: PointLink | null;
}

export interface DensityGrid {
  cols: number;
  rows: number;
  /** Ground position of the centre of cell (0, 0). */
  x0: number;
  y0: number;
  cellM: number;
  /** Row-major (row = y index), per square metre; sums to ~1 over the plane. */
  values: Float32Array;
  max: number;
  samples: number;
}

export interface DensityOptions {
  /** Cell size in metres. */
  cellM?: number;
  /** Gaussian kernel standard deviation in metres. */
  bandwidthM?: number;
}

/**
 * Gaussian kernel density of the positions over the stage area. Each sample
 * adds a kernel that integrates to 1/n, truncated at 3 standard deviations,
 * so panels with different counts share one scale. An empty input gives an
 * all-zero grid with `samples: 0`.
 */
export function densityGrid(points: readonly { x: number; y: number }[], options: DensityOptions = {}): DensityGrid {
  const cellM = options.cellM ?? 0.25;
  const h = options.bandwidthM ?? 0.8;
  if (!(cellM > 0) || !(h > 0)) throw new Error("cellM and bandwidthM must be positive");
  const cols = Math.ceil((2 * STAGE_EXTENT.halfWidth) / cellM);
  const rows = Math.ceil((2 * STAGE_EXTENT.halfLength) / cellM);
  const x0 = -STAGE_EXTENT.halfWidth + cellM / 2;
  const y0 = -STAGE_EXTENT.halfLength + cellM / 2;
  const values = new Float32Array(cols * rows);
  const n = points.length;
  if (n > 0) {
    const reach = Math.ceil((3 * h) / cellM);
    const norm = 1 / (2 * Math.PI * h * h * n);
    for (const p of points) {
      if (!Number.isFinite(p.x) || !Number.isFinite(p.y)) throw new Error("Positions must be finite numbers");
      const ci = Math.round((p.x - x0) / cellM);
      const ri = Math.round((p.y - y0) / cellM);
      for (let r = Math.max(0, ri - reach); r <= Math.min(rows - 1, ri + reach); r++) {
        const dy = y0 + r * cellM - p.y;
        for (let c = Math.max(0, ci - reach); c <= Math.min(cols - 1, ci + reach); c++) {
          const dx = x0 + c * cellM - p.x;
          values[r * cols + c] += norm * Math.exp(-(dx * dx + dy * dy) / (2 * h * h));
        }
      }
    }
  }
  let max = 0;
  for (const v of values) if (v > max) max = v;
  return { cols, rows, x0, y0, cellM, values, max, samples: n };
}

/** Counts by quality, so the views can show how many positions are estimated. */
export function countByQuality(points: readonly PositionSample[]) {
  let observed = 0;
  let estimated = 0;
  for (const p of points) {
    if (p.quality === "observed") observed += 1;
    else estimated += 1;
  }
  return { observed, estimated };
}
