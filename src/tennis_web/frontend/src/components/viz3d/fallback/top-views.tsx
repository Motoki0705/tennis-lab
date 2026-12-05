/**
 * 2D stand-ins for the 3D views, drawn from the same props: the court from
 * above (trajectories, serves, positions) and the skeleton from behind. They
 * keep selection working so the video link stays reachable without WebGL.
 */
import type { CSSProperties } from "react";

import { CourtSvg } from "@/components/court/court-svg";
import { ShotMark } from "@/components/court/shot-mark";
import { cn } from "@/lib/utils";
import type { CourtVec3 } from "@/lib/viz3d/coords";
import { DENSITY_RAMP, densityStyle, NEUTRAL, SIDE_COLOR, STAGE } from "@/lib/viz3d/palette";
import { type DensityGrid, densityCells, type PositionSample } from "@/lib/viz3d/positions";
import type { CourtSide } from "@/lib/viz3d/side";
import { headCenter, limbSide, type PoseSequence, samplePose, SKELETONS } from "@/lib/viz3d/skeleton";
import type { TrajectoryCategory, TrajectoryItem } from "@/lib/viz3d/trajectories";

/** The dark stage colours, so the 2D view matches the 3D one and keeps the validated contrast. */
const STAGE_VARS = {
  "--court-surface": STAGE.court,
  "--court-apron": STAGE.apron,
  "--court-line": "rgb(233 241 238 / 0.85)",
  "--court-net": STAGE.net,
} as CSSProperties;

export function TrajectoryTopView({
  items,
  categories,
  selectedId,
  onSelect,
  title,
  half = "full",
  className,
}: {
  items: readonly TrajectoryItem[];
  categories: readonly TrajectoryCategory[];
  selectedId: string | null;
  onSelect?: (id: string | null) => void;
  title: string;
  half?: "full" | "far";
  className?: string;
}) {
  const colorOf = new Map(categories.map((c) => [c.id, c]));
  const ordered = selectedId ? [...items.filter((i) => i.id !== selectedId), ...items.filter((i) => i.id === selectedId)] : items;
  return (
    <div style={STAGE_VARS} className={cn("overflow-hidden rounded-xl", className)} data-testid="trajectory-top-view">
      <CourtSvg title={title} half={half}>
        {ordered.map((item) => {
          const category = colorOf.get(item.category);
          const color = category?.color ?? NEUTRAL;
          const focused = item.id === selectedId;
          const dimmed = selectedId !== null && !focused;
          return (
            <g key={item.id} opacity={dimmed ? 0.25 : 1} onClick={onSelect ? () => onSelect(item.id) : undefined} className={onSelect ? "cursor-pointer" : undefined}>
              {item.segments.map((segment, k) => (
                <polyline
                  key={k}
                  points={segment.map((s) => `${s[1]},${s[2]}`).join(" ")}
                  fill="none"
                  stroke={color}
                  strokeWidth={focused ? 0.16 : 0.08}
                  strokeDasharray={category?.dashed ? "0.35 0.25" : undefined}
                  strokeLinecap="round"
                />
              ))}
              {item.bounce && (
                <ShotMark x={item.bounce.x} y={item.bounce.y} color={color} call={item.bounce.call} estimated={item.bounce.source === "estimated"} r={focused ? 0.28 : 0.2} />
              )}
            </g>
          );
        })}
      </CourtSvg>
    </div>
  );
}

export function PositionTopView({
  samples,
  density,
  scaleMax,
  showPoints,
  showDensity,
  selectedId,
  onSelect,
  title,
  className,
}: {
  samples: readonly PositionSample[];
  /** Per-pair density of this panel, scaled by `scaleMax` (shared by the compared panels). */
  density: readonly { side: CourtSide; grid: DensityGrid }[];
  scaleMax: number;
  showPoints: boolean;
  showDensity: boolean;
  selectedId: string | null;
  onSelect?: (id: string | null) => void;
  title: string;
  className?: string;
}) {
  return (
    <div style={STAGE_VARS} className={cn("overflow-hidden rounded-xl", className)} data-testid="position-top-view">
      <CourtSvg title={title}>
        {showDensity && (
          <g data-testid="density-cells">
            {density.map(({ side, grid }) =>
              densityCells(grid, scaleMax).map((c, i) => {
                const { rgb, alpha } = densityStyle(DENSITY_RAMP[side], c.v);
                const half = grid.cellM / 2;
                return (
                  <rect
                    key={`${side}-${i}`}
                    x={c.x - half}
                    y={c.y - half}
                    width={grid.cellM}
                    height={grid.cellM}
                    fill={`rgb(${rgb.join(" ")})`}
                    fillOpacity={alpha}
                  />
                );
              }),
            )}
          </g>
        )}
        {showPoints && (
          <g data-testid="position-marks">
            {samples.map((s) => {
              const color = SIDE_COLOR[s.side];
              const focused = s.id === selectedId;
              const r = focused ? 0.3 : 0.18;
              const opacity = selectedId && !focused ? 0.3 : 1;
              const onClick = onSelect ? () => onSelect(s.id) : undefined;
              if (s.quality === "observed") return <circle key={s.id} cx={s.x} cy={s.y} r={r} fill={color} opacity={opacity * 0.9} onClick={onClick} />;
              return (
                <g key={s.id} opacity={opacity} onClick={onClick}>
                  {s.quality === "unknown" && <circle cx={s.x} cy={s.y} r={r * 0.6} fill={NEUTRAL} />}
                  <circle cx={s.x} cy={s.y} r={r} fill="none" stroke={color} strokeWidth={0.07} />
                </g>
              );
            })}
          </g>
        )}
      </CourtSvg>
    </div>
  );
}

/** Horizontal extent (metres, seen from behind the `behind` end) of the sequences over all their frames. */
function backSpan(sequences: readonly PoseSequence[], behind: (s: PoseSequence) => CourtSide): { min: number; max: number } | null {
  let min = Infinity;
  let max = -Infinity;
  for (const s of sequences) {
    const flip = behind(s) === "A" ? 1 : -1;
    for (const f of s.frames)
      for (const j of f.joints)
        if (j) {
          min = Math.min(min, flip * j[0]);
          max = Math.max(max, flip * j[0]);
        }
  }
  return Number.isFinite(min) ? { min, max } : null;
}

/** The width every back view of these sequences shares (each seen from its own end), so side-by-side panels match. */
export function backViewWidth(sequences: readonly PoseSequence[]): number {
  return Math.max(
    0,
    ...sequences.map((s) => {
      const span = backSpan([s], (x) => x.side);
      return span ? span.max - span.min + 0.8 : 0;
    }),
  );
}

/**
 * The skeleton at `time` seen from behind the `behind` end (A: from y < 0,
 * B: from y > 0), so left and right match the 3D "behind" view. The frame
 * covers the whole swing, so the figure keeps its scale while the time changes.
 */
export function PoseBackView({
  sequences,
  behind,
  time,
  title,
  widthM,
}: {
  sequences: readonly PoseSequence[];
  /** The end the viewer stands behind (overlaid sequences are already turned to it). */
  behind: CourtSide;
  time: number;
  title: string;
  /** Minimum frame width in metres (from `backViewWidth`, shared by panels). */
  widthM: number;
}) {
  const flip = behind === "A" ? 1 : -1;
  const poses = sequences.map((s) => ({ sequence: s, pose: samplePose(s, time) }));
  const span = backSpan(sequences, () => behind);
  if (!span || poses.every(({ pose }) => !pose || pose.present === 0)) {
    return <p className="rounded-xl border px-3 py-6 text-center text-sm text-muted-foreground">この時刻の姿勢はありません。</p>;
  }
  const width = Math.max(widthM, span.max - span.min + 0.8);
  const minX = (span.min + span.max) / 2 - width / 2;
  const maxX = minX + width;
  const height = 2.2;
  return (
    <svg
      viewBox={`${minX} ${-height} ${maxX - minX} ${height + 0.1}`}
      className="block h-auto max-h-[420px] w-full rounded-xl"
      style={{ background: STAGE.backgroundBottom }}
      role="img"
      aria-label={title}
      data-testid="pose-back-view"
    >
      <line x1={minX} y1={0} x2={maxX} y2={0} stroke={STAGE.line} strokeWidth={0.01} opacity={0.4} />
      {poses.map(({ sequence, pose }) => {
        if (!pose) return null;
        const def = SKELETONS[sequence.skeleton];
        const p = (j: CourtVec3 | null) => (j ? ([flip * j[0], -j[2]] as const) : null);
        const head = p(headCenter(def, pose.joints));
        return (
          <g key={sequence.id}>
            {def.bones.map(([a, b]) => {
              const pa = p(pose.joints[a]);
              const pb = p(pose.joints[b]);
              if (!pa || !pb) return null;
              return (
                <line
                  key={`${a}-${b}`}
                  x1={pa[0]}
                  y1={pa[1]}
                  x2={pb[0]}
                  y2={pb[1]}
                  stroke={sequence.color}
                  strokeOpacity={limbSide(def, b) === "left" ? 0.6 : 1}
                  strokeWidth={0.045}
                  strokeLinecap="round"
                />
              );
            })}
            {head && <circle cx={head[0]} cy={head[1]} r={0.1} fill={sequence.color} />}
          </g>
        );
      })}
    </svg>
  );
}
