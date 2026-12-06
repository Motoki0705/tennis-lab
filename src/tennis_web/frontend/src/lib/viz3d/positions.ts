/**
 * Player positions on the ground (court frame, `coords.ts`) and the density
 * drawn from them. The density is a display aid that shows where positions
 * gather; it is not a statistic and the views say so with the sample count.
 */
import type { GroundRect } from "./coords";
import { containsGround, type CourtFrame, courtFrame, withinCourtLimit } from "./court-frame";
import type { PointLink } from "./point-link";
import { COURT_SIDES, type CourtSide } from "./side";

/**
 * How the position was obtained. `unknown` is kept (not guessed or dropped)
 * when the backend could not tell; each kind has its own mark.
 */
export type PositionQuality = "observed" | "estimated" | "unknown";

export const POSITION_QUALITY_LABEL: Record<PositionQuality, string> = {
  observed: "観測",
  estimated: "推定",
  unknown: "観測か推定か不明",
};

export interface PositionSample {
  id: string;
  side: CourtSide;
  playerId: string | null;
  x: number;
  y: number;
  /** Filled = observed, ring = estimated, ring with a grey centre = unknown; never colour alone. */
  quality: PositionQuality;
  /** Comparison group chosen by the caller, e.g. "won" / "lost". */
  group: string;
  label: string;
  point: PointLink | null;
}

export interface DensityGrid {
  cols: number;
  rows: number;
  /** Ground position of the centre of cell (0, 0): half a cell inside the ground's corner. */
  x0: number;
  y0: number;
  cellM: number;
  /**
   * The ground covered (the display's). The last column and row are cut at its
   * edge when its size is not a whole number of cells, in 2D and 3D alike.
   */
  ground: GroundRect;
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
 * Gaussian kernel density of the positions over the display's ground
 * (`CourtFrame.ground`, which holds every valid position). Each sample adds
 * a kernel that integrates to 1/n, truncated at 3 standard deviations and at
 * the ground's edge, so panels with different counts share one scale. An
 * empty input gives an all-zero grid with `samples: 0`. A position off the
 * ground is a caller error.
 */
export function densityGrid(points: readonly { x: number; y: number }[], ground: GroundRect, options: DensityOptions = {}): DensityGrid {
  const cellM = options.cellM ?? 0.25;
  const h = options.bandwidthM ?? 0.8;
  if (!(cellM > 0) || !(h > 0)) throw new Error("cellM and bandwidthM must be positive");
  const cols = Math.ceil((ground.maxX - ground.minX) / cellM);
  const rows = Math.ceil((ground.maxY - ground.minY) / cellM);
  const x0 = ground.minX + cellM / 2;
  const y0 = ground.minY + cellM / 2;
  const values = new Float32Array(cols * rows);
  const n = points.length;
  if (n > 0) {
    const reach = Math.ceil((3 * h) / cellM);
    const norm = 1 / (2 * Math.PI * h * h * n);
    for (const p of points) {
      if (!Number.isFinite(p.x) || !Number.isFinite(p.y)) throw new Error("Positions must be finite numbers");
      if (!containsGround(ground, p.x, p.y)) throw new Error(`Position ${p.x}, ${p.y} is off the ground of the density`);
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
  return { cols, rows, x0, y0, cellM, ground: { ...ground }, values, max, samples: n };
}

/** Counts by quality, so the views can show how many positions are estimated or unknown. */
export function countByQuality(points: readonly PositionSample[]): Record<PositionQuality, number> {
  const counts: Record<PositionQuality, number> = { observed: 0, estimated: 0, unknown: 0 };
  for (const p of points) counts[p.quality] += 1;
  return counts;
}

/** Positions drawn at once by default, and the most a caller may ask for. */
export const DEFAULT_POSITION_LIMIT = 2000;
export const MAX_POSITION_LIMIT = 5000;
/**
 * Most groups compared side by side (one panel each). More panels would leave
 * no width for the court on a phone; groups beyond it are counted, not drawn.
 */
export const MAX_POSITION_GROUPS = 4;

export interface PositionGroup {
  id: string;
  label: string;
}

export interface PreparedPositions {
  /** One entry per drawn group (the first `MAX_POSITION_GROUPS`, in the caller's order), with the samples drawn there. */
  panels: { group: PositionGroup; samples: PositionSample[] }[];
  /** Groups beyond `MAX_POSITION_GROUPS`, not drawn. */
  hiddenGroups: PositionGroup[];
  /** Every input sample is in exactly one of these counts. */
  counts: {
    total: number;
    drawn: number;
    /** Too far from the court to be real (`positionInRange`). */
    outOfRange: number;
    /** Hidden by the pair filter. */
    hiddenBySide: number;
    /** In no compared group (e.g. the point's winner is not confirmed). */
    outsideGroups: number;
    /** In a group beyond `MAX_POSITION_GROUPS`. */
    overGroupLimit: number;
    /** Beyond the drawing limit (input order). */
    overLimit: number;
  };
}

/**
 * Whether play can reach the position (`COURT_LIMIT_M`); one it cannot is
 * counted as out of range and not drawn. A non-finite position is a caller
 * error (the adapter leaves a missing one out and counts it as missing).
 */
export function positionInRange(s: PositionSample): boolean {
  if (!Number.isFinite(s.x) || !Number.isFinite(s.y)) throw new Error(`Position ${JSON.stringify(s.id)} is not finite`);
  return withinCourtLimit([s.x, s.y, 0]);
}

/**
 * The court a position display shows (`courtFrame`): the stage with every
 * position in range the caller gives, not only the drawn ones, so filters
 * never move the camera or resize the court. Shared by the panels, the 3D
 * view, the density and the 2D view.
 */
export function positionFrame(samples: readonly PositionSample[]): CourtFrame {
  return courtFrame(samples.filter(positionInRange).map((s): [number, number, number] => [s.x, s.y, 0]));
}

/**
 * Chooses what the position view draws: out-of-range positions are counted
 * out first, then the pair filter, then the compared groups (at most
 * `MAX_POSITION_GROUPS` panels), then the drawing limit in input order.
 * Nothing is dropped without being counted. Duplicate ids, a non-finite
 * position and an out-of-range limit are caller errors.
 */
export function preparePositions(
  samples: readonly PositionSample[],
  groups: readonly PositionGroup[],
  options: { sides: "all" | CourtSide; limit?: number },
): PreparedPositions {
  const limit = options.limit ?? DEFAULT_POSITION_LIMIT;
  if (!Number.isInteger(limit) || limit < 1 || limit > MAX_POSITION_LIMIT) {
    throw new Error(`limit must be an integer in 1..${MAX_POSITION_LIMIT} (got ${limit})`);
  }
  const ids = new Set<string>();
  for (const s of samples) {
    if (ids.has(s.id)) throw new Error(`Duplicate position id ${JSON.stringify(s.id)}`);
    ids.add(s.id);
  }
  const groupIds = new Set(groups.map((g) => g.id));
  if (groupIds.size !== groups.length) throw new Error("Position group ids must be unique");
  const shownGroups = groups.slice(0, MAX_POSITION_GROUPS);
  const shownIds = new Set(shownGroups.map((g) => g.id));
  const inRange = samples.filter(positionInRange);
  const bySide = inRange.filter((s) => options.sides === "all" || s.side === options.sides);
  const inGroups = bySide.filter((s) => groupIds.has(s.group));
  const inShown = inGroups.filter((s) => shownIds.has(s.group));
  const drawn = inShown.slice(0, limit);
  return {
    panels: shownGroups.map((group) => ({ group, samples: drawn.filter((s) => s.group === group.id) })),
    hiddenGroups: groups.slice(MAX_POSITION_GROUPS),
    counts: {
      total: samples.length,
      drawn: drawn.length,
      outOfRange: samples.length - inRange.length,
      hiddenBySide: inRange.length - bySide.length,
      outsideGroups: bySide.length - inGroups.length,
      overGroupLimit: inGroups.length - inShown.length,
      overLimit: inShown.length - drawn.length,
    },
  };
}

/** Density per pair for one panel's samples (only the pairs being shown), over the display's ground. */
export function densityBySide(samples: readonly PositionSample[], sides: "all" | CourtSide, ground: GroundRect): { side: CourtSide; grid: DensityGrid }[] {
  return COURT_SIDES.filter((side) => sides === "all" || sides === side).map((side) => ({
    side,
    grid: densityGrid(
      samples.filter((s) => s.side === side),
      ground,
    ),
  }));
}

/** Cells drawn below this share of the shared maximum are left out (transparent). */
export const DENSITY_FLOOR = 0.02;

/** A visible density cell: its centre (where the density is), its value (0..1) and the ground it covers, cut at the grid's edge. */
export interface DensityCell {
  x: number;
  y: number;
  v: number;
  area: GroundRect;
}

/**
 * The visible cells of a density grid, scaled by the maximum shared by the
 * compared panels (0..1), for the 2D view. Same floor as the 3D surface, and
 * cut at the grid's ground like it (`DensityGrid.ground`).
 */
export function densityCells(grid: DensityGrid, scaleMax: number): DensityCell[] {
  if (!(scaleMax > 0)) return [];
  const cells: DensityCell[] = [];
  const half = grid.cellM / 2;
  const { ground } = grid;
  for (let i = 0; i < grid.values.length; i++) {
    const v = grid.values[i] / scaleMax;
    if (v < DENSITY_FLOOR) continue;
    const x = grid.x0 + (i % grid.cols) * grid.cellM;
    const y = grid.y0 + Math.floor(i / grid.cols) * grid.cellM;
    const area = { minX: x - half, maxX: Math.min(x + half, ground.maxX), minY: y - half, maxY: Math.min(y + half, ground.maxY) };
    cells.push({ x, y, v: Math.min(1, v), area });
  }
  return cells;
}
