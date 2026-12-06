"use client";

import dynamic from "next/dynamic";
import { useMemo, useState } from "react";

import type { MissingCount } from "@/lib/viz3d/missing";
import { PANEL_GAP_PX, positionPanelLayout } from "@/lib/viz3d/panels";
import { DENSITY_RAMP, SIDE_COLOR, STAGE } from "@/lib/viz3d/palette";
import {
  countByQuality,
  DEFAULT_POSITION_LIMIT,
  densityBySide,
  MAX_POSITION_GROUPS,
  POSITION_QUALITY_LABEL,
  positionFrame,
  type PositionGroup,
  type PositionSample,
  preparePositions,
} from "@/lib/viz3d/positions";
import { COURT_SIDES, type CourtSide } from "@/lib/viz3d/side";
import type { ViewPreset } from "@/lib/viz3d/view";

import { Segmented } from "@/components/controls/segmented";

import { CoverageNote, LegendChip, SelectionCard } from "./controls";
import { PositionTopView } from "./fallback/top-views";
import { HoverNote } from "./hover-note";
import { VizFrame } from "./viz-frame";

const PositionScene = dynamic(() => import("./scenes/position-scene"), { ssr: false });

export type { PositionGroup } from "@/lib/viz3d/positions";

export interface PositionViewProps {
  title: string;
  samples: readonly PositionSample[];
  /**
   * Groups compared side by side, e.g. points won and lost (the first
   * `MAX_POSITION_GROUPS` are drawn). Samples in other groups are counted, not drawn.
   */
  groups: readonly PositionGroup[];
  /** Positions the backend could not give for the same selection, by reason. */
  missing?: readonly MissingCount[];
  sideLabels: Record<CourtSide, string>;
  /** Drawing budget; positions beyond it are counted, not drawn. */
  limit?: number;
  onOpenPoint?: (pointId: string) => void;
  initialView?: ViewPreset;
  height?: string;
  showPerf?: boolean;
}

export type PositionDisplay = "both" | "points" | "density";

const QUALITY_MARKS = [
  { quality: "observed", label: "観測した位置", shape: "dot" },
  { quality: "estimated", label: "推定した位置", shape: "ring" },
  { quality: "unknown", label: "観測か推定か不明", shape: "ring-core" },
] as const;

/**
 * Where the players stood: discs per position and a density surface, with
 * the groups (e.g. won/lost) in synchronised panels sharing one colour scale.
 * The 2D stand-in follows the same display choice.
 */
export function PositionView({
  title,
  samples,
  groups,
  missing = [],
  sideLabels,
  limit = DEFAULT_POSITION_LIMIT,
  onOpenPoint,
  initialView = "top",
  height,
  showPerf,
}: PositionViewProps) {
  const [display, setDisplay] = useState<PositionDisplay>("both");
  const [sides, setSides] = useState<"all" | CourtSide>("all");
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [hoveredId, setHoveredId] = useState<string | null>(null);

  const prepared = useMemo(() => preparePositions(samples, groups, { sides, limit }), [samples, groups, sides, limit]);
  // One frame for the panels, the 3D view, the density and the 2D view; from every sample in range, so filters never move it.
  const court = useMemo(() => positionFrame(samples), [samples]);
  const panels = useMemo(
    () =>
      prepared.panels.map((p) => ({
        key: p.group.id,
        label: p.group.label,
        samples: p.samples,
        density: densityBySide(p.samples, sides, court.ground),
      })),
    [prepared, sides, court],
  );
  const scaleMax = Math.max(0, ...panels.flatMap((p) => p.density.map((d) => d.grid.max)));
  const layout = positionPanelLayout(panels.length);
  const shown = useMemo(() => panels.flatMap((p) => p.samples), [panels]);
  const quality = countByQuality(shown);
  const selected = shown.find((s) => s.id === selectedId) ?? null;
  const hovered = hoveredId ? (shown.find((s) => s.id === hoveredId) ?? null) : null;
  const shownSides = COURT_SIDES.filter((side) => sides === "all" || sides === side);

  const overlay = (
    <div
      className="pointer-events-none absolute inset-0 grid"
      style={{ gap: PANEL_GAP_PX, gridTemplateColumns: `repeat(${panels.length}, minmax(0, 1fr))` }}
      data-testid="position-panel-labels"
    >
      {panels.map((p) => (
        <div key={p.key} className="relative rounded-lg ring-1 ring-white/10">
          <span className="absolute top-1.5 left-2 rounded-md bg-black/50 px-2 py-0.5 text-[11px] font-medium" style={{ color: STAGE.ink }}>
            {p.label}
          </span>
        </div>
      ))}
      {hovered && !selected && <HoverNote title={hovered.label} details={[{ label: "位置", value: POSITION_QUALITY_LABEL[hovered.quality] }]} />}
    </div>
  );

  return (
    <div className="flex flex-col gap-3">
      <div className="flex flex-wrap items-center gap-2">
        <Segmented
          compact
          label="表示"
          value={display}
          options={[
            ["both", "点と密度"],
            ["points", "点"],
            ["density", "密度"],
          ]}
          onChange={setDisplay}
        />
        <Segmented
          compact
          label="ペア"
          value={sides}
          options={[
            ["all", "両方"],
            ["A", sideLabels.A],
            ["B", sideLabels.B],
          ]}
          onChange={setSides}
        />
      </div>
      <div className="flex flex-wrap items-center gap-x-3 gap-y-1" data-testid="position-legend">
        {shownSides.map((side) => (
          <LegendChip key={side} color={SIDE_COLOR[side]} shape="dot" label={sideLabels[side]} />
        ))}
        {display !== "density" && QUALITY_MARKS.map(({ quality, label, shape }) => (
          <LegendChip key={quality} color="#6b7280" shape={shape} label={label} />
        ))}
        {display !== "points" && <DensityKey sides={shownSides} />}
      </div>
      <VizFrame
        label={title}
        initialView={initialView}
        focus={court.focus}
        ground={court.ground}
        height={height}
        showPerf={showPerf}
        layoutKey={String(panels.length)}
        overlay={overlay}
        fallback={
          <div className="grid gap-1.5" style={{ gridTemplateColumns: `repeat(${panels.length}, minmax(0, 1fr))` }}>
            {panels.map((p) => (
              <figure key={p.key} className="flex flex-col gap-1">
                <figcaption className="text-xs font-medium">
                  {p.label}
                </figcaption>
                <PositionTopView
                  title={`${title}（${p.label}）`}
                  samples={p.samples}
                  density={p.density}
                  scaleMax={scaleMax}
                  showPoints={display !== "density"}
                  showDensity={display !== "points"}
                  selectedId={selectedId}
                  onSelect={setSelectedId}
                  ground={court.ground}
                />
              </figure>
            ))}
          </div>
        }
      >
        {(frame) => (
          <PositionScene
            frame={frame}
            panels={panels}
            layout={layout}
            showPoints={display !== "density"}
            showDensity={display !== "points"}
            scaleMax={scaleMax}
            selectedId={selectedId}
            onHover={setHoveredId}
            onSelect={setSelectedId}
          />
        )}
      </VizFrame>
      <details className="rounded-lg border px-3 py-2">
        <summary className="cursor-pointer text-xs font-medium">表示の内訳</summary>
        <div className="space-y-1.5 pt-2 text-xs text-muted-foreground">
          <CoverageNote
            drawn={prepared.counts.drawn}
            unit="点"
            missing={missing}
            overLimit={prepared.counts.overLimit}
            hiddenByFilter={prepared.counts.hiddenBySide}
            others={[
              { label: "範囲外（コートから遠すぎる位置）", count: prepared.counts.outOfRange },
              { label: "比べる組に入らない（勝敗が未確定など）", count: prepared.counts.outsideGroups },
              { label: "上限を超えた組の位置", count: prepared.counts.overGroupLimit },
            ]}
            notes={hiddenGroupsNote(prepared.hiddenGroups)}
          />
          <p className="tabular-nums">
            {panels.map((panel) => `${panel.label} ${panel.samples.length}点`).join("・")}
          </p>
          <p className="tabular-nums">
            {shownSides.map((side) => `${sideLabels[side]} ${shown.filter((sample) => sample.side === side).length}点`).join("・")}
          </p>
          <p className="tabular-nums">
            {QUALITY_MARKS.map((mark) => `${mark.label} ${quality[mark.quality]}点`).join("・")}
          </p>
          {display !== "points" && (
            <p>密度は位置の集まり具合を見るための表示です（各枠の点の数で割り、枠の間で同じ目盛り）。点が少ない枠の濃淡は、1点の違いでも大きく変わります。</p>
          )}
        </div>
      </details>
      {onOpenPoint && shown.length > 0 && display !== "density" && (
        <label className="flex min-w-0 flex-col gap-1.5 text-sm font-medium">
          位置を選ぶ
          <select
            className="h-9 w-full max-w-sm rounded-lg border bg-card px-2 text-sm font-normal focus-visible:outline-2 focus-visible:outline-ring"
            value={selected?.id ?? ""}
            onChange={(event) => setSelectedId(event.currentTarget.value || null)}
          >
            <option value="">位置を選択してください</option>
            {panels.filter((panel) => panel.samples.length > 0).map((panel) => (
              <optgroup key={panel.key} label={panel.label}>
                {panel.samples.map((sample) => <option key={sample.id} value={sample.id}>{sample.label}</option>)}
              </optgroup>
            ))}
          </select>
        </label>
      )}
      {selected && (
        <SelectionCard
          title={selected.label}
          details={[
            { label: "ペア", value: sideLabels[selected.side] },
            { label: "位置", value: `${POSITION_QUALITY_LABEL[selected.quality]}（x ${selected.x.toFixed(1)} m・y ${selected.y.toFixed(1)} m）` },
          ]}
          point={selected.point}
          onOpenPoint={onOpenPoint}
          onClear={() => setSelectedId(null)}
        />
      )}
    </div>
  );
}

/** Groups beyond the panel limit, named (the first few) so the reader knows what is missing. */
function hiddenGroupsNote(hidden: readonly PositionGroup[]): string[] {
  if (hidden.length === 0) return [];
  const names = hidden.slice(0, 3).map((g) => g.label).join("・");
  return [`比べる組は${MAX_POSITION_GROUPS}組まで描き、残り${hidden.length}組（${names}${hidden.length > 3 ? "ほか" : ""}）は描かない`];
}

function DensityKey({ sides }: { sides: readonly CourtSide[] }) {
  return (
    <span className="inline-flex items-center gap-2 text-xs" data-testid="density-key">
      <span className="text-muted-foreground">密度</span>
      {sides.map((side) => (
        <span key={side} className="inline-flex items-center gap-1">
          <span className="text-muted-foreground">低</span>
          <span
            aria-hidden
            className="inline-block h-2 w-14 rounded-full"
            style={{ background: `linear-gradient(90deg, ${DENSITY_RAMP[side].join(", ")})` }}
          />
          <span className="text-muted-foreground">高</span>
        </span>
      ))}
    </span>
  );
}
