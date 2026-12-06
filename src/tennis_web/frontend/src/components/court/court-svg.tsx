import { COURT } from "@/lib/court/geometry";
import { cn } from "@/lib/utils";
import { type GroundRect, STAGE_GROUND } from "@/lib/viz3d/coords";

/** How far below the net the far-half crop reaches (metres), so marks on the net stay whole. */
const FAR_HALF_FROM_M = -1.2;

export function CourtOrientationNotice({ count }: { count: number }) {
  return count > 0 ? (
    <p className="rounded bg-card px-2 py-1 text-xs text-muted-foreground">打った向きが不明なため、図に表示できない打球が{count}本あります。</p>
  ) : null;
}

/**
 * Top view of a soft tennis court in metres. Children are drawn in court
 * coordinates with y pointing up the screen (towards the far end).
 */
export function CourtSvg({
  children,
  className,
  title,
  half = "full",
  ground = STAGE_GROUND,
}: {
  children?: React.ReactNode;
  className?: string;
  title: string;
  /** Crop to the far half (where shots from the near side land). */
  half?: "full" | "far";
  /**
   * The ground shown, run-off included (default: the stage). A 3D part's
   * stand-in passes its `CourtFrame.ground`, so it shows what its 3D view does.
   */
  ground?: GroundRect;
}) {
  const minY = half === "full" ? ground.minY : FAR_HALF_FROM_M;
  const width = ground.maxX - ground.minX;
  const lw = 0.07;
  const hl = COURT.halfLength;
  const dw = COURT.doublesHalfWidth;
  const sw = COURT.singlesHalfWidth;
  const sl = COURT.serviceLineFromNet;
  return (
    <svg
      viewBox={`${ground.minX} ${-ground.maxY} ${width} ${ground.maxY - minY}`}
      className={cn("block h-auto w-full select-none", className)}
      role="img"
      aria-label={title}
    >
      <rect x={ground.minX} y={-ground.maxY} width={width} height={ground.maxY - ground.minY} fill="var(--court-apron)" />
      <rect x={-dw} y={-hl} width={2 * dw} height={2 * hl} fill="var(--court-surface)" />
      <g stroke="var(--court-line)" strokeWidth={lw} fill="none">
        <rect x={-dw} y={-hl} width={2 * dw} height={2 * hl} />
        <line x1={-sw} y1={-hl} x2={-sw} y2={hl} />
        <line x1={sw} y1={-hl} x2={sw} y2={hl} />
        <line x1={-sw} y1={-sl} x2={sw} y2={-sl} />
        <line x1={-sw} y1={sl} x2={sw} y2={sl} />
        <line x1={0} y1={-sl} x2={0} y2={sl} />
      </g>
      <line x1={-dw - 0.5} y1={0} x2={dw + 0.5} y2={0} stroke="var(--court-net)" strokeWidth={0.14} />
      <g transform="scale(1,-1)">{children}</g>
    </svg>
  );
}
