"use client";

import dynamic from "next/dynamic";
import { useMemo, useState } from "react";

import { SERVE_PANELS } from "@/lib/viz3d/panels";
import { OUTCOME_CATEGORIES } from "@/lib/viz3d/outcome";
import { STAGE } from "@/lib/viz3d/palette";
import { stepId } from "@/lib/viz3d/selection";
import {
  layoutServes,
  serveToTrajectory,
  SERVE_GRID,
  SERVE_OUTCOME_LABEL,
  SERVE_SIDE_LABEL,
  type ServeDisplay,
  type ServeItem,
  type ServeSide,
} from "@/lib/viz3d/serves";
import { DEFAULT_TRAJECTORY_LIMIT, isolatedPointsNote, trajectoryFrame } from "@/lib/viz3d/trajectories";
import type { ViewPreset } from "@/lib/viz3d/view";

import { Segmented } from "@/components/controls/segmented";

import { CoverageNote, LegendChip, SelectionCard } from "./controls";
import { TrajectoryTopView } from "./fallback/top-views";
import { HoverNote } from "./hover-note";
import { LandingLegend } from "./landing-mark";
import { VizFrame } from "./viz-frame";

const TrajectoryScene = dynamic(() => import("./scenes/trajectory-scene"), { ssr: false });

const SERVE_CATEGORIES = OUTCOME_CATEGORIES;

type NumberFilter = "all" | "1" | "2";
type SideFilter = "all" | ServeSide;

export interface ServeViewProps {
  title: string;
  /** Serves of one server (or one pair), already chosen by the caller. */
  serves: readonly ServeItem[];
  /** The end the serves are hit from; sets the default camera behind the server. */
  serverSide: "A" | "B";
  /** Drawing budget for both displays; serves beyond it are counted, not drawn. */
  limit?: number;
  onOpenPoint?: (pointId: string) => void;
  height?: string;
  showPerf?: boolean;
}

/**
 * Serves by court side (deuce/ad) and point won/lost: four synchronised panels
 * that rotate together, or all serves overlaid on one court.
 */
export function ServeView({ title, serves, serverSide, limit = DEFAULT_TRAJECTORY_LIMIT, onOpenPoint, height, showPerf }: ServeViewProps) {
  const [mode, setMode] = useState<ServeDisplay>("grid");
  const [number, setNumber] = useState<NumberFilter>("all");
  const [side, setSide] = useState<SideFilter>("all");
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [hoveredId, setHoveredId] = useState<string | null>(null);

  const { panels, counts, missing, problems, isolatedPoints } = useMemo(
    () =>
      layoutServes(serves, {
        display: mode,
        serveNumber: number === "all" ? "all" : (Number(number) as 1 | 2),
        serveSide: side,
        limit,
      }),
    [serves, mode, number, side, limit],
  );
  // One frame for the four panels, the 3D view and the 2D view; from every valid serve, so the filters never move it.
  const court = useMemo(() => trajectoryFrame(serves.map(serveToTrajectory)), [serves]);
  const shown = panels.flatMap((p) => p.items);
  const ids = shown.map((i) => i.id);
  const selected = shown.find((i) => i.id === selectedId) ?? null;
  const hovered = hoveredId ? (shown.find((i) => i.id === hoveredId) ?? null) : null;
  const initialView: ViewPreset = serverSide === "A" ? "behind_a" : "behind_b";

  const overlay =
    mode === "grid" ? (
      <div className="pointer-events-none absolute inset-0 grid grid-cols-2 grid-rows-2" style={{ gap: SERVE_PANELS.gapPx }} data-testid="serve-grid-labels">
        {SERVE_GRID.map((c, i) => (
          <div key={i} className="relative rounded-lg ring-1 ring-white/10">
            <span
              className="absolute top-1.5 left-2 rounded-md bg-black/50 px-2 py-0.5 text-[11px] font-medium"
              style={{ color: STAGE.ink }}
            >
              {SERVE_SIDE_LABEL[c.serveSide]}・{SERVE_OUTCOME_LABEL[c.outcome]}{" "}
              <span className="tabular-nums" style={{ color: STAGE.inkSecondary }}>
                {panels[i]?.items.length ?? 0}本
              </span>
            </span>
          </div>
        ))}
        {hovered && !selected && <HoverNote title={hovered.label} details={hovered.details} />}
      </div>
    ) : hovered && !selected ? (
      <HoverNote title={hovered.label} details={hovered.details} />
    ) : null;

  return (
    <div className="flex flex-col gap-3">
      <div className="flex flex-wrap items-center gap-2">
        <Segmented
          compact
          label="並べ方"
          value={mode}
          options={[
            ["grid", "4つに並べる"],
            ["overlay", "重ねる"],
          ]}
          onChange={setMode}
        />
        <Segmented
          compact
          label="サーブ"
          value={number}
          options={[
            ["all", "すべて"],
            ["1", "第1"],
            ["2", "第2"],
          ]}
          onChange={setNumber}
        />
        {mode === "overlay" && (
          <Segmented
            compact
            label="サイド"
            value={side}
            options={[
              ["all", "両方"],
              ["deuce", "デュース"],
              ["ad", "アド"],
            ]}
            onChange={setSide}
          />
        )}
      </div>
      <div className="flex flex-wrap gap-2">
        {SERVE_CATEGORIES.filter((c) => mode === "overlay" || c.id !== "unresolved").map((c) => (
          <LegendChip
            key={c.id}
            color={c.color}
            dashed={c.dashed}
            label={c.label}
            count={shown.filter((i) => i.category === c.id).length}
            unit="本"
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
        layoutKey={mode}
        overlay={overlay}
        fallback={
          mode === "grid" ? (
            <div className="grid grid-cols-2 gap-1.5">
              {SERVE_GRID.map((c, i) => (
                <figure key={i} className="flex flex-col gap-1">
                  <figcaption className="text-xs font-medium">
                    {SERVE_SIDE_LABEL[c.serveSide]}・{SERVE_OUTCOME_LABEL[c.outcome]} {panels[i].items.length}本
                  </figcaption>
                  <TrajectoryTopView
                    title={`${title}（${SERVE_SIDE_LABEL[c.serveSide]}・${SERVE_OUTCOME_LABEL[c.outcome]}）`}
                    items={panels[i].items}
                    categories={SERVE_CATEGORIES}
                    selectedId={selectedId}
                    onSelect={setSelectedId}
                    ground={court.ground}
                  />
                </figure>
              ))}
            </div>
          ) : (
            <TrajectoryTopView title={title} items={panels[0].items} categories={SERVE_CATEGORIES} selectedId={selectedId} onSelect={setSelectedId} ground={court.ground} />
          )
        }
      >
        {(frame) => (
          <TrajectoryScene
            frame={frame}
            panels={panels}
            layout={mode === "grid" ? SERVE_PANELS : null}
            categories={SERVE_CATEGORIES}
            selectedId={selected ? selected.id : null}
            hoveredId={hoveredId}
            onHover={setHoveredId}
            onSelect={setSelectedId}
          />
        )}
      </VizFrame>
      <CoverageNote
        drawn={counts.drawn}
        unit="本"
        missing={missing}
        invalid={problems}
        overLimit={counts.overLimit}
        hiddenByFilter={counts.hiddenByFilter}
        others={[
          { label: "4つの枠に入らない（サイド不明）", count: counts.sideUnknown },
          { label: "4つの枠に入らない（勝敗未確定）", count: counts.outcomeUnknown },
        ]}
        notes={isolatedPointsNote(isolatedPoints)}
      />
      {shown.length > 0 && (
        <button
          type="button"
          className="self-start rounded-md border px-3 py-1.5 text-xs font-medium hover:bg-muted"
          onClick={() => setSelectedId(ids[0])}
        >
          最初の軌道を選ぶ
        </button>
      )}
      {selected ? (
        <SelectionCard
          title={selected.label}
          details={selected.details}
          point={selected.point}
          onOpenPoint={onOpenPoint}
          onClear={() => setSelectedId(null)}
          onStep={(d) => setSelectedId(stepId(ids, selectedId, d))}
          position={`${ids.indexOf(selected.id) + 1} / ${ids.length}`}
        />
      ) : null}
    </div>
  );
}
