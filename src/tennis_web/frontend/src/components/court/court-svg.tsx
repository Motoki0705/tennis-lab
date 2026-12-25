import { COURT, COURT_GROUND, type GroundRect } from "@/lib/court/geometry";
import { cn } from "@/lib/utils";

/**
 * Top view of a soft tennis court in metres. Children are drawn in court
 * coordinates with y pointing up the screen (towards the far end).
 */
export function CourtSvg({ children, className, title, ground = COURT_GROUND }: {
  children?: React.ReactNode;
  className?: string;
  title: string;
  /** The ground shown (default: the court and its margin). */
  ground?: GroundRect;
}) {
  const [width, height] = [ground.maxX - ground.minX, ground.maxY - ground.minY];
  const lw = 0.07;
  const hl = COURT.halfLength;
  const dw = COURT.doublesHalfWidth;
  const sw = COURT.singlesHalfWidth;
  const sl = COURT.serviceLineFromNet;
  return (
    <svg
      viewBox={`${ground.minX} ${-ground.maxY} ${width} ${height}`}
      className={cn("block h-auto w-full select-none", className)}
      role="img"
      aria-label={title}
    >
      <rect x={ground.minX} y={-ground.maxY} width={width} height={height} fill="var(--court-apron)" />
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
