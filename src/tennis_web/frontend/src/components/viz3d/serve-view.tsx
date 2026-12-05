"use client";

import dynamic from "next/dynamic";
import { useMemo, useState } from "react";

import type { PanelLayout } from "@/lib/viz3d/panels";
import { OUTCOME_CATEGORIES } from "@/lib/viz3d/outcome";
import { STAGE } from "@/lib/viz3d/palette";
import { stepId } from "@/lib/viz3d/selection";
import {
  SERVE_SIDE_LABEL,
  groupServes,
  SERVE_GRID,
  SERVE_OUTCOME_LABEL,
  type ServeSide,
  type ServeItem,
  serveCellKey,
} from "@/lib/viz3d/serves";
import { prepareTrajectories, type TrajectoryItem } from "@/lib/viz3d/trajectories";
import type { ViewPreset } from "@/lib/viz3d/view";

import { CoverageNote, LegendChip, Segmented, SelectionCard } from "./controls";
import { TrajectoryTopView } from "./fallback/top-views";
import { HoverNote } from "./hover-note";
import { VizFrame } from "./viz-frame";

const TrajectoryScene = dynamic(() => import("./scenes/trajectory-scene"), { ssr: false });

const SERVE_CATEGORIES = OUTCOME_CATEGORIES;

const GRID: PanelLayout = { cols: 2, rows: 2, gapPx: 6 };

type Mode = "grid" | "overlay";
type NumberFilter = "all" | "1" | "2";
type SideFilter = "all" | ServeSide;

function toItem(serve: ServeItem): TrajectoryItem {
  return {
    id: serve.id,
    segments: serve.segments,
    category: serve.outcome ?? "unresolved",
    bounce: serve.bounce,
    point: serve.point,
    label: serve.label,
    details: [
      { label: "サイド", value: serve.serveSide ? SERVE_SIDE_LABEL[serve.serveSide] : "不明" },
      { label: "ポイント", value: serve.outcome ? SERVE_OUTCOME_LABEL[serve.outcome] : "未確定" },
      ...(serve.details ?? []),
    ],
  };
}

export interface ServeViewProps {
  title: string;
  /** Serves of one server (or one pair), already chosen by the caller. */
  serves: readonly ServeItem[];
  /** The end the serves are hit from; sets the default camera behind the server. */
  serverSide: "A" | "B";
  onOpenPoint?: (pointId: string) => void;
  height?: string;
  showPerf?: boolean;
}

/**
 * Serves by court side (deuce/ad) and point won/lost: four synchronised panels
 * that rotate together, or all serves overlaid on one court.
 */
export function ServeView({ title, serves, serverSide, onOpenPoint, height, showPerf }: ServeViewProps) {
  const [mode, setMode] = useState<Mode>("grid");
  const [number, setNumber] = useState<NumberFilter>("all");
  const [side, setSide] = useState<SideFilter>("all");
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [hoveredId, setHoveredId] = useState<string | null>(null);

  const filtered = useMemo(
    () => serves.filter((s) => number === "all" || String(s.serveNumber) === number),
    [serves, number],
  );
  const groups = useMemo(() => groupServes(filtered), [filtered]);
  const overlayItems = useMemo(
    () => filtered.filter((s) => side === "all" || s.serveSide === side).map(toItem),
    [filtered, side],
  );
  // Validation runs on everything shown, so invalid samples are counted in both modes.
  const prepared = useMemo(() => prepareTrajectories(filtered.map(toItem), SERVE_CATEGORIES), [filtered]);
  const invalidIds = useMemo(() => new Set(prepared.invalid.map((i) => i.id)), [prepared]);

  const panels = useMemo(
    () =>
      mode === "grid"
        ? SERVE_GRID.map((c) => {
            const key = serveCellKey(c.serveSide, c.outcome);
            return { key, items: groups.cells[key].map(toItem).filter((i) => !invalidIds.has(i.id)) };
          })
        : [{ key: "overlay", items: overlayItems.filter((i) => !invalidIds.has(i.id)) }],
    [mode, groups, overlayItems, invalidIds],
  );
  const shown = panels.flatMap((p) => p.items);
  const ids = shown.map((i) => i.id);
  const selected = shown.find((i) => i.id === selectedId) ?? null;
  const hovered = hoveredId ? (shown.find((i) => i.id === hoveredId) ?? null) : null;
  const initialView: ViewPreset = serverSide === "A" ? "behind_a" : "behind_b";

  const overlay =
    mode === "grid" ? (
      <div className="pointer-events-none absolute inset-0 grid grid-cols-2 grid-rows-2" style={{ gap: GRID.gapPx }} data-testid="serve-grid-labels">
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
          label="並べ方"
          value={mode}
          options={[
            { id: "grid", label: "4つに並べる" },
            { id: "overlay", label: "重ねる" },
          ]}
          onChange={setMode}
        />
        <Segmented
          label="サーブ"
          value={number}
          options={[
            { id: "all", label: "すべて" },
            { id: "1", label: "第1" },
            { id: "2", label: "第2" },
          ]}
          onChange={setNumber}
        />
        {mode === "overlay" && (
          <Segmented
            label="サイド"
            value={side}
            options={[
              { id: "all", label: "両方" },
              { id: "deuce", label: "デュース" },
              { id: "ad", label: "アド" },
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
      <VizFrame
        label={title}
        initialView={initialView}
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
                  />
                </figure>
              ))}
            </div>
          ) : (
            <TrajectoryTopView title={title} items={panels[0].items} categories={SERVE_CATEGORIES} selectedId={selectedId} onSelect={setSelectedId} />
          )
        }
      >
        {(frame) => (
          <TrajectoryScene
            frame={frame}
            panels={panels}
            layout={mode === "grid" ? GRID : null}
            categories={SERVE_CATEGORIES}
            selectedId={selected ? selected.id : null}
            hoveredId={hoveredId}
            onHover={setHoveredId}
            onSelect={setSelectedId}
          />
        )}
      </VizFrame>
      <CoverageNote
        drawn={shown.length}
        unit="本"
        invalid={prepared.invalid.length}
        hiddenByFilter={serves.length - filtered.length + (mode === "overlay" ? filtered.length - overlayItems.length : 0)}
        extra={
          mode === "grid" && groups.sideUnknown + groups.outcomeUnknown > 0 ? (
            <span className="tabular-nums">
              ・4つの枠に入らない {groups.sideUnknown + groups.outcomeUnknown}本（サイド不明 {groups.sideUnknown}・勝敗未確定 {groups.outcomeUnknown}）
            </span>
          ) : null
        }
      />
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
      ) : (
        <p className="text-xs text-muted-foreground">4つの枠は同じカメラで一緒に回ります。サーブをタップ（クリック）すると強調し、そのポイントのページ（映像があれば映像）へ移れます。</p>
      )}
    </div>
  );
}
