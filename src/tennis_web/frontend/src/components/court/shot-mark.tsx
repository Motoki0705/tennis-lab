import type { LandingCall } from "@/lib/contract/types";

/** A landing or contact mark. Out-balls use a cross so the call never relies on colour. */
export function ShotMark({
  x,
  y,
  color,
  call,
  estimated,
  r = 0.24,
  dimmed = false,
}: {
  x: number;
  y: number;
  color: string;
  call: LandingCall | "contact";
  estimated: boolean;
  r?: number;
  dimmed?: boolean;
}) {
  const opacity = dimmed ? 0.18 : 1;
  if (call === "out") {
    const d = r * 1.05;
    return (
      <g opacity={opacity}>
        <circle cx={x} cy={y} r={r * 1.5} fill="white" opacity={0.85} />
        <path
          d={`M${x - d} ${y - d}L${x + d} ${y + d}M${x - d} ${y + d}L${x + d} ${y - d}`}
          stroke="var(--status-critical)"
          strokeWidth={r * 0.55}
          strokeLinecap="round"
        />
      </g>
    );
  }
  if (call === "unknown") {
    return (
      <circle
        cx={x}
        cy={y}
        r={r}
        fill="rgb(255 255 255 / 0.55)"
        stroke="rgb(40 40 40 / 0.7)"
        strokeWidth={r * 0.35}
        strokeDasharray={`${r * 0.5} ${r * 0.35}`}
        opacity={opacity}
      />
    );
  }
  if (call === "contact") {
    return (
      <rect
        x={x - r}
        y={y - r}
        width={2 * r}
        height={2 * r}
        rx={r * 0.3}
        fill={estimated ? "white" : color}
        stroke={estimated ? color : "white"}
        strokeWidth={r * 0.35}
        opacity={opacity}
        transform={`rotate(45 ${x} ${y})`}
      />
    );
  }
  return (
    <circle
      cx={x}
      cy={y}
      r={r}
      fill={estimated ? "white" : color}
      stroke={estimated ? color : "white"}
      strokeWidth={r * 0.4}
      strokeDasharray={estimated ? `${r * 0.6} ${r * 0.4}` : undefined}
      opacity={opacity}
    />
  );
}
