/**
 * 2D stand-ins for the 3D views, drawn from the same props: the court from
 * above (trajectories, serves, positions) and the skeleton from behind. They
 * keep selection working so the video link stays reachable without WebGL.
 */
import type { CSSProperties } from "react";

import { CourtSvg } from "@/components/court/court-svg";
import { ShotMark } from "@/components/court/shot-mark";
import { cn } from "@/lib/utils";
import { NEUTRAL, SIDE_COLOR, STAGE } from "@/lib/viz3d/palette";
import type { PositionSample } from "@/lib/viz3d/positions";
import { bones, JOINT_INDEX, jointCountOf, limbSide, type PoseSequence, samplePose } from "@/lib/viz3d/skeleton";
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
  selectedId,
  onSelect,
  title,
  className,
}: {
  samples: readonly PositionSample[];
  selectedId: string | null;
  onSelect?: (id: string | null) => void;
  title: string;
  className?: string;
}) {
  return (
    <div style={STAGE_VARS} className={cn("overflow-hidden rounded-xl", className)} data-testid="position-top-view">
      <CourtSvg title={title}>
        {samples.map((s) => {
          const color = SIDE_COLOR[s.side];
          const focused = s.id === selectedId;
          const r = focused ? 0.3 : 0.18;
          return s.quality === "observed" ? (
            <circle key={s.id} cx={s.x} cy={s.y} r={r} fill={color} opacity={selectedId && !focused ? 0.3 : 0.9} onClick={onSelect ? () => onSelect(s.id) : undefined} />
          ) : (
            <circle key={s.id} cx={s.x} cy={s.y} r={r} fill="none" stroke={color} strokeWidth={0.07} opacity={selectedId && !focused ? 0.3 : 1} onClick={onSelect ? () => onSelect(s.id) : undefined} />
          );
        })}
      </CourtSvg>
    </div>
  );
}

/**
 * The skeleton at `time`, seen from behind the player's end (pair A: from
 * y < 0, pair B: from y > 0), so left and right match the 3D "behind" view.
 */
/** Horizontal extent (metres, seen from behind) of the sequences over all their frames. */
function backSpan(sequences: readonly PoseSequence[]): { min: number; max: number } | null {
  let min = Infinity;
  let max = -Infinity;
  for (const s of sequences) {
    const flip = s.side === "A" ? 1 : -1;
    for (const f of s.frames)
      for (const j of f.joints)
        if (j) {
          min = Math.min(min, flip * j[0]);
          max = Math.max(max, flip * j[0]);
        }
  }
  return Number.isFinite(min) ? { min, max } : null;
}

/** The width every back view of these sequences shares, so side-by-side panels match. */
export function backViewWidth(sequences: readonly PoseSequence[]): number {
  return Math.max(0, ...sequences.map((s) => {
    const span = backSpan([s]);
    return span ? span.max - span.min + 0.8 : 0;
  }));
}

/**
 * The skeleton at `time` seen from behind the player's end. The frame covers
 * the whole swing (not only this moment), so the figure keeps its scale while
 * the time changes.
 */
export function PoseBackView({
  sequences,
  time,
  title,
  widthM,
}: {
  sequences: readonly PoseSequence[];
  time: number;
  title: string;
  /** Minimum frame width in metres (from `backViewWidth`, shared by panels). */
  widthM: number;
}) {
  const poses = sequences.map((s) => ({ sequence: s, pose: samplePose(s, time) }));
  const span = backSpan(sequences);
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
        const count = jointCountOf(pose.joints.length);
        const flip = sequence.side === "A" ? 1 : -1;
        const p = (i: number) => {
          const j = pose.joints[i];
          return j ? ([flip * j[0], -j[2]] as const) : null;
        };
        return (
          <g key={sequence.id}>
            {bones(count).map(([a, b]) => {
              const pa = p(a);
              const pb = p(b);
              if (!pa || !pb || b === JOINT_INDEX.head) return null;
              return (
                <line
                  key={`${a}-${b}`}
                  x1={pa[0]}
                  y1={pa[1]}
                  x2={pb[0]}
                  y2={pb[1]}
                  stroke={sequence.color}
                  strokeOpacity={limbSide(b) === "left" ? 0.6 : 1}
                  strokeWidth={0.045}
                  strokeLinecap="round"
                />
              );
            })}
            {p(JOINT_INDEX.head) && <circle cx={p(JOINT_INDEX.head)![0]} cy={p(JOINT_INDEX.head)![1]} r={0.1} fill={sequence.color} />}
          </g>
        );
      })}
    </svg>
  );
}
