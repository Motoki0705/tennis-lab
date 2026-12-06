import { LANDING_CALL, LANDING_SOURCE_LABEL, type LandingMarkStyle, type LandingShape } from "@/lib/viz3d/landing";

/**
 * A landing mark in SVG user units (metres on the 2D court), following
 * `landing.ts` like the 3D layer: fill = source, shape and colour = call.
 */
export function LandingMarkSvg({ x, y, r, mark, color }: { x: number; y: number; r: number; mark: LandingMarkStyle; color: string }) {
  const c = mark.color ?? color;
  return <LandingShapeSvg shape={mark.shape} filled={mark.filled} x={x} y={y} r={r} color={c} />;
}

function LandingShapeSvg({ shape, filled, x, y, r, color }: { shape: LandingShape; filled: boolean; x: number; y: number; r: number; color: string }) {
  const paint = filled ? { fill: color } : { fill: "none", stroke: color, strokeWidth: r * 0.42 };
  if (shape === "circle") return <circle cx={x} cy={y} r={filled ? r : r * 0.8} {...paint} data-mark={`circle-${filled ? "filled" : "ring"}`} />;
  if (shape === "square") {
    const h = filled ? r * 0.9 : r * 0.72;
    return <rect x={x - h} y={y - h} width={2 * h} height={2 * h} {...paint} data-mark={`square-${filled ? "filled" : "ring"}`} />;
  }
  const d = filled ? r * 1.3 : r * 1.05;
  return <polygon points={`${x},${y - d} ${x + d},${y} ${x},${y + d} ${x - d},${y}`} {...paint} data-mark={`diamond-${filled ? "filled" : "ring"}`} />;
}

function Icon({ shape, filled, color }: { shape: LandingShape; filled: boolean; color: string }) {
  return (
    <svg viewBox="-1 -1 2 2" className="size-3.5 shrink-0" aria-hidden>
      <LandingShapeSvg shape={shape} filled={filled} x={0} y={0} r={0.62} color={color} />
    </svg>
  );
}

/** The key to the landing marks, shared by every trajectory view and its 2D stand-in. */
export function LandingLegend() {
  return (
    <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-xs" data-testid="landing-legend">
      <span className="text-muted-foreground">着地の印</span>
      <span className="inline-flex items-center gap-1">
        <Icon shape="circle" filled color="currentColor" />
        {LANDING_SOURCE_LABEL.observed}（塗り）
      </span>
      <span className="inline-flex items-center gap-1">
        <Icon shape="circle" filled={false} color="currentColor" />
        {LANDING_SOURCE_LABEL.estimated}（輪）
      </span>
      <span aria-hidden className="text-muted-foreground">
        ／
      </span>
      {(["in", "out", "unknown"] as const).map((call) => (
        <span key={call} className="inline-flex items-center gap-1">
          <Icon shape={LANDING_CALL[call].shape} filled color={LANDING_CALL[call].color ?? "currentColor"} />
          {LANDING_CALL[call].label}
          {call === "in" && "（線と同じ色）"}
        </span>
      ))}
    </div>
  );
}
