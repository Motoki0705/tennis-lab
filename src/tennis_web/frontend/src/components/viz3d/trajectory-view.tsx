"use client";

import dynamic from "next/dynamic";
import { useMemo, useState } from "react";

import type { MissingCount } from "@/lib/viz3d/missing";
import { stepId } from "@/lib/viz3d/selection";
import {
  countByCategory,
  DEFAULT_TRAJECTORY_LIMIT,
  isolatedPoints,
  isolatedPointsNote,
  prepareTrajectories,
  trajectoryFrame,
  problemCounts,
  type TrajectoryCategory,
  type TrajectoryItem,
} from "@/lib/viz3d/trajectories";
import type { ViewPreset } from "@/lib/viz3d/view";

import { CoverageNote, LegendChip, SelectionCard } from "./controls";
import { TrajectoryTopView } from "./fallback/top-views";
import { HoverNote } from "./hover-note";
import { LandingLegend } from "./landing-mark";
import { VizFrame } from "./viz-frame";

const TrajectoryScene = dynamic(() => import("./scenes/trajectory-scene"), { ssr: false });

export interface TrajectoryViewProps {
  /** Accessible name and the title of the 2D stand-in. */
  title: string;
  items: readonly TrajectoryItem[];
  /** Colour groups in display order (see `palette.ts` for the slots). */
  categories: readonly TrajectoryCategory[];
  /** Shots in the selection without a trajectory, by reason. */
  missing?: readonly MissingCount[];
  /** Drawing budget; items beyond it are counted, not drawn. */
  limit?: number;
  /** Opens the point's video (e.g. navigates to the point list). */
  onOpenPoint?: (pointId: string) => void;
  initialView?: ViewPreset;
  height?: string;
  showPerf?: boolean;
}

/**
 * Ball trajectories over the 3D court: many at once, coloured by group, with
 * one emphasised on hover or tap and a link to its point video.
 */
export function TrajectoryView({
  title,
  items,
  categories,
  missing = [],
  limit = DEFAULT_TRAJECTORY_LIMIT,
  onOpenPoint,
  initialView = "behind_a",
  height,
  showPerf,
}: TrajectoryViewProps) {
  const [hidden, setHidden] = useState<ReadonlySet<string>>(new Set());
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [hoveredId, setHoveredId] = useState<string | null>(null);

  const prepared = useMemo(() => prepareTrajectories(items, categories, limit), [items, categories, limit]);
  // One frame for the 3D view and the 2D view; from every valid item, so the legend filter and the limit never move it.
  const court = useMemo(() => trajectoryFrame(items), [items]);
  const visible = useMemo(() => prepared.drawn.filter((i) => !hidden.has(i.category)), [prepared, hidden]);
  const counts = useMemo(() => countByCategory(prepared.drawn, categories), [prepared, categories]);
  const panels = useMemo(() => [{ key: "all", items: visible }], [visible]);
  const selected = visible.find((i) => i.id === selectedId) ?? null;
  const hovered = hoveredId ? (visible.find((i) => i.id === hoveredId) ?? null) : null;
  const ids = useMemo(() => visible.map((i) => i.id), [visible]);

  return (
    <div className="flex flex-col gap-3">
      <div className="flex flex-wrap gap-2" aria-label="凡例（押すと表示を切り替え）">
        {counts.map(({ category, count }) => (
          <LegendChip
            key={category.id}
            color={category.color}
            dashed={category.dashed}
            label={category.label}
            count={count}
            unit="本"
            hidden={hidden.has(category.id)}
            onToggle={() =>
              setHidden((h) => {
                const next = new Set(h);
                if (next.has(category.id)) next.delete(category.id);
                else next.add(category.id);
                return next;
              })
            }
          />
        ))}
      </div>
      <LandingLegend />
      <VizFrame
        label={title}
        initialView={initialView}
        focus={court.focus}
        ground={court.ground}
        height={height}
        showPerf={showPerf}
        overlay={hovered && !selected ? <HoverNote title={hovered.label} details={hovered.details} /> : null}
        fallback={<TrajectoryTopView title={title} items={visible} categories={categories} selectedId={selectedId} onSelect={setSelectedId} ground={court.ground} />}
      >
        {(frame) => (
          <TrajectoryScene
            frame={frame}
            panels={panels}
            layout={null}
            categories={categories}
            selectedId={selected ? selected.id : null}
            hoveredId={hoveredId}
            onHover={setHoveredId}
            onSelect={setSelectedId}
          />
        )}
      </VizFrame>
      <CoverageNote
        drawn={visible.length}
        unit="本"
        missing={missing}
        invalid={problemCounts(prepared.invalid)}
        overLimit={prepared.overLimit}
        hiddenByFilter={prepared.drawn.length - visible.length}
        notes={isolatedPointsNote(visible.reduce((n, item) => n + isolatedPoints(item), 0))}
      />
      {selected ? (
        <SelectionCard
          title={selected.label}
          details={[{ label: "色の組", value: categories.find((c) => c.id === selected.category)?.label ?? selected.category }, ...(selected.details ?? [])]}
          point={selected.point}
          onOpenPoint={onOpenPoint}
          onClear={() => setSelectedId(null)}
          onStep={(d) => setSelectedId(stepId(ids, selectedId, d))}
          position={`${ids.indexOf(selected.id) + 1} / ${ids.length}`}
        />
      ) : (
        <p className="text-xs text-muted-foreground">
          軌道・着地の印をタップ（クリック）すると1本を強調し、そのポイントのページ（映像があれば映像）へ移れます。
          {ids.length > 0 && (
            <button type="button" className="ml-1 underline underline-offset-2" onClick={() => setSelectedId(ids[0])}>
              一覧の先頭から順に見る
            </button>
          )}
        </p>
      )}
    </div>
  );
}
