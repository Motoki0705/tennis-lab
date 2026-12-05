/**
 * 2D stand-ins for the 3D views, drawn from the same props: the court from
 * above (trajectories, serves, positions) and the skeleton from behind. They
 * keep selection working so the video link stays reachable without WebGL.
 */
import type { CSSProperties } from "react";

import { CourtSvg } from "@/components/court/court-svg";
import { cn } from "@/lib/utils";
import { type BackViewFrame, backViewBox, backX } from "@/lib/viz3d/back-view";
import type { CourtVec3, GroundRect } from "@/lib/viz3d/coords";
import { landingMark } from "@/lib/viz3d/landing";
import { DENSITY_RAMP, densityStyle, NEUTRAL, SIDE_COLOR, STAGE } from "@/lib/viz3d/palette";
import { type DensityGrid, densityCells, type PositionSample } from "@/lib/viz3d/positions";
import type { CourtSide } from "@/lib/viz3d/side";
import {
  headCenter,
  limbSide,
  type PoseSequence,
  type SampledPose,
  samplePose,
  type SkeletonDef,
  SKELETONS,
  visibleGhostTimes,
} from "@/lib/viz3d/skeleton";
import type { TrajectoryCategory, TrajectoryItem } from "@/lib/viz3d/trajectories";

import { LandingMarkSvg } from "../landing-mark";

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
  ground,
  className,
}: {
  items: readonly TrajectoryItem[];
  categories: readonly TrajectoryCategory[];
  selectedId: string | null;
  onSelect?: (id: string | null) => void;
  title: string;
  /** The display's ground (`trajectoryFrame`), shared with its 3D view and the other panels; it holds every valid item. */
  ground: GroundRect;
  className?: string;
}) {
  const colorOf = new Map(categories.map((c) => [c.id, c]));
  const ordered = selectedId ? [...items.filter((i) => i.id !== selectedId), ...items.filter((i) => i.id === selectedId)] : items;
  return (
    <div style={STAGE_VARS} className={cn("overflow-hidden rounded-xl", className)} data-testid="trajectory-top-view">
      <CourtSvg title={title} ground={ground}>
        {ordered.map((item) => {
          const category = colorOf.get(item.category);
          const color = category?.color ?? NEUTRAL;
          const focused = item.id === selectedId;
          const dimmed = selectedId !== null && !focused;
          return (
            <g key={item.id} opacity={dimmed ? 0.25 : 1} onClick={onSelect ? () => onSelect(item.id) : undefined} className={onSelect ? "cursor-pointer" : undefined}>
              {item.segments.map((segment, k) =>
                // A single-sample piece has no line (the view counts it as an isolated point).
                segment.length < 2 ? null : (
                  <polyline
                    key={k}
                    points={segment.map((s) => `${s[1]},${s[2]}`).join(" ")}
                    fill="none"
                    stroke={color}
                    strokeWidth={focused ? 0.16 : 0.08}
                    strokeDasharray={category?.dashed ? "0.35 0.25" : undefined}
                    strokeLinecap="round"
                  />
                ),
              )}
              {item.bounce && <LandingMarkSvg x={item.bounce.x} y={item.bounce.y} r={focused ? 0.28 : 0.2} mark={landingMark(item.bounce)} color={color} />}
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
  ground,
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
  /** The display's ground (`positionFrame`), shared with its 3D view, the density grid and the other panels. */
  ground: GroundRect;
  className?: string;
}) {
  return (
    <div style={STAGE_VARS} className={cn("overflow-hidden rounded-xl", className)} data-testid="position-top-view">
      <CourtSvg title={title} ground={ground}>
        {showDensity && (
          <g data-testid="density-cells">
            {density.map(({ side, grid }) =>
              densityCells(grid, scaleMax).map((c, i) => {
                const { rgb, alpha } = densityStyle(DENSITY_RAMP[side], c.v);
                return (
                  <rect
                    key={`${side}-${i}`}
                    x={c.area.minX}
                    y={c.area.minY}
                    width={c.area.maxX - c.area.minX}
                    height={c.area.maxY - c.area.minY}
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

/**
 * The skeletons at `time` seen from behind the `behind` end (A: from y < 0,
 * B: from y > 0), so left and right match the 3D "behind" view, with faint
 * ghosts at `ghostTimes` like the 3D view. Every present joint is drawn (a
 * joint whose neighbours are missing is a dot without bones), and the ghosts
 * stay when the figure itself is missing at `time`. The frame (`backViewBox`)
 * covers every valid joint of the whole swing, so the figure keeps its scale
 * while the time changes and a raised arm is never cut.
 */
export function PoseBackView({
  sequences,
  behind,
  time,
  ghostTimes,
  title,
  frame,
}: {
  sequences: readonly PoseSequence[];
  /** The end the viewer stands behind (overlaid sequences are already turned to it). */
  behind: CourtSide;
  time: number;
  /** Times drawn as faint stick figures (the same as the 3D view's). */
  ghostTimes: readonly number[];
  title: string;
  /** The smallest frame, shared by side-by-side panels (`backViewFrame`). */
  frame: BackViewFrame;
}) {
  const box = backViewBox(sequences, behind, frame);
  const present = (pose: SampledPose | null): pose is SampledPose => pose !== null && pose.present > 0;
  const figures = sequences.map((sequence) => ({ sequence, pose: samplePose(sequence, time) }));
  const ghosts = sequences.flatMap((sequence) =>
    visibleGhostTimes(sequence, ghostTimes, time).map((t) => ({ sequence, t, pose: samplePose(sequence, t) })),
  );
  const missingNow = figures.filter(({ pose }) => !present(pose)).map(({ sequence }) => sequence.label);
  if (!box || (missingNow.length === sequences.length && !ghosts.some(({ pose }) => present(pose)))) {
    return <p className="rounded-xl border px-3 py-6 text-center text-sm text-muted-foreground">この時刻の姿勢はありません。</p>;
  }
  const p = (j: CourtVec3 | null) => (j ? ([backX(behind, j), -j[2]] as const) : null);
  const bonesOf = (def: SkeletonDef, joints: readonly (CourtVec3 | null)[]) =>
    def.bones.flatMap(([a, b]) => {
      const pa = p(joints[a]);
      const pb = p(joints[b]);
      return pa && pb ? [{ key: `${a}-${b}`, to: b, pa, pb }] : [];
    });
  /** Present joints as dots; `skip` leaves out joints drawn otherwise (the head). */
  const jointsOf = (joints: readonly (CourtVec3 | null)[], skip: ReadonlySet<number>) =>
    joints.flatMap((j, i) => {
      const q = skip.has(i) ? null : p(j);
      return q ? [{ key: i, q }] : [];
    });
  const none = new Set<number>();
  return (
    <div className="flex flex-col gap-1">
      <svg
        viewBox={`${box.minX} ${box.minY} ${box.width} ${box.height}`}
        className="block h-auto max-h-[420px] w-full rounded-xl"
        style={{ background: STAGE.backgroundBottom }}
        role="img"
        aria-label={title}
        data-testid="pose-back-view"
      >
        <line x1={box.minX} y1={0} x2={box.minX + box.width} y2={0} stroke={STAGE.line} strokeWidth={0.01} opacity={0.4} />
        {ghosts.map(({ sequence, t, pose }) => {
          if (!present(pose)) return null;
          const def = SKELETONS[sequence.skeleton];
          return (
            <g key={`ghost-${sequence.id}-${t}`} data-testid="pose-ghost" opacity={0.35}>
              {bonesOf(def, pose.joints).map((b) => (
                <line key={b.key} x1={b.pa[0]} y1={b.pa[1]} x2={b.pb[0]} y2={b.pb[1]} stroke={STAGE.ink} strokeWidth={0.025} />
              ))}
              {jointsOf(pose.joints, none).map((j) => (
                <circle key={j.key} data-joint cx={j.q[0]} cy={j.q[1]} r={0.025} fill={STAGE.ink} />
              ))}
            </g>
          );
        })}
        {figures.map(({ sequence, pose }) => {
          if (!present(pose)) return null;
          const def = SKELETONS[sequence.skeleton];
          const head = p(headCenter(def, pose.joints));
          return (
            <g key={sequence.id} data-testid="pose-figure">
              {bonesOf(def, pose.joints).map((b) => (
                <line
                  key={b.key}
                  x1={b.pa[0]}
                  y1={b.pa[1]}
                  x2={b.pb[0]}
                  y2={b.pb[1]}
                  stroke={sequence.color}
                  strokeOpacity={limbSide(def, b.to) === "left" ? 0.6 : 1}
                  strokeWidth={0.045}
                  strokeLinecap="round"
                />
              ))}
              {jointsOf(pose.joints, new Set(def.head)).map((j) => (
                <circle key={j.key} data-joint cx={j.q[0]} cy={j.q[1]} r={0.035} fill={STAGE.ink} stroke={sequence.color} strokeWidth={0.015} />
              ))}
              {head && <circle cx={head[0]} cy={head[1]} r={0.1} fill={sequence.color} />}
            </g>
          );
        })}
      </svg>
      {missingNow.length > 0 && (
        <p className="text-xs text-muted-foreground" data-testid="pose-missing-now">
          この時刻の姿勢なし: {missingNow.join("、")}
          {ghosts.some(({ pose }) => present(pose)) && "（薄い線は固定時刻の姿勢）"}
        </p>
      )}
    </div>
  );
}
