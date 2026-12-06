"use client";

import { ChevronRight } from "lucide-react";

import { parseParam, Segmented } from "@/components/controls/segmented";
import {
  ANALYSIS_STROKES,
  CONTACT_ZONES,
  isAnalysisStroke,
  shotConditionKey,
  ZONE_LABEL,
  type ShotCellSet,
} from "@/lib/contract/shot-analysis";
import type { AnalysisStroke, ShotAnalysisRow, SideId } from "@/lib/contract/types";
import { metricText, SIDE_COLOR, sideOf, STROKE_LABEL } from "@/lib/format";
import { cn } from "@/lib/utils";
import { MeasureStrip, measureDomains, type MeasureDomain } from "./measure-strip";
import { MissSummary, ShotRateDetails } from "./miss-summary";
import { ShotCourt } from "./shot-court";
import { ShotList } from "./shot-list";
import {
  filterByResult,
  isUnplaced,
  MatchCoverage,
  readResultFilter,
  ResultPicker,
  ShotCourtLegend,
  SidePicker,
  unattributedShots,
  unplacedShots,
  useShotParams,
  type ShotScreenData,
} from "./shot-screen";

/**
 * The shots of a landing map in disjoint groups: drawn at the landing, drawn
 * where the path into the net ends, placed on the court but with nothing to
 * draw here, and without court coordinates at all.
 */
function landingCounts(rows: ShotAnalysisRow[]) {
  const net = (r: ShotAnalysisRow) => !r.landing && r.practicalOutcome?.result === "net_error" && r.trajectory !== null;
  return {
    landed: rows.filter((r) => r.landing).length,
    net: rows.filter(net).length,
    missing: rows.filter((r) => !r.landing && !net(r) && !isUnplaced(r)).length,
    unplaced: unplacedShots(rows),
  };
}

function StrokeCard({
  stroke,
  side,
  cells,
  rows,
  selected,
  onSelect,
  domains,
}: {
  stroke: AnalysisStroke;
  side: SideId;
  cells: ShotCellSet;
  rows: ShotAnalysisRow[];
  selected: boolean;
  onSelect: () => void;
  domains: { speed: MeasureDomain | null; height: MeasureDomain | null };
}) {
  const color = SIDE_COLOR[side];
  const counts = landingCounts(rows);
  return (
    <article
      aria-labelledby={`stroke-${stroke}`}
      className={cn(
        "flex flex-col gap-3 rounded-2xl border bg-card p-3 transition sm:p-4",
        selected ? "border-foreground/40 shadow-md ring-1 ring-foreground/20" : "hover:border-foreground/20",
      )}
    >
      <div className="flex items-center justify-between gap-2">
        <h3 id={`stroke-${stroke}`} className="min-w-0">
          <button onClick={onSelect} aria-pressed={selected} className="flex items-baseline gap-2 text-left hover:underline">
            <span className="text-base font-semibold whitespace-nowrap">{STROKE_LABEL[stroke]}</span>
          </button>
        </h3>
        <span className="flex items-center gap-1.5">
          <button onClick={onSelect} aria-label={`${STROKE_LABEL[stroke]}を詳しく見る`} className="rounded-md p-0.5 hover:bg-muted">
            <ChevronRight className={cn("size-4 text-muted-foreground transition", selected && "rotate-90 text-foreground")} aria-hidden />
          </button>
        </span>
      </div>
      <div className="grid grid-cols-[8rem_minmax(0,1fr)] gap-3 sm:grid-cols-1">
        <figure className="flex flex-col gap-1">
          <div className="overflow-hidden rounded-lg bg-court-apron">
            <ShotCourt
              side={side}
              shots={rows}
              color={color}
              title={`${STROKE_LABEL[stroke]}の着地点`}
              half="far"
              show={{ trajectory: false, contact: false }}
            />
          </div>
          <figcaption>
            <details className="text-[11px] leading-snug text-muted-foreground">
              <summary className="cursor-pointer">着地点の詳細</summary>
              <p>
                着地点 {counts.landed}本・ネット {counts.net}本・着地点なし {counts.missing}本
                {counts.unplaced > 0 && `・座標を出せない打球 ${counts.unplaced}本`}
              </p>
            </details>
          </figcaption>
        </figure>
        <div className="flex min-w-0 flex-col gap-3">
          <MissSummary cells={cells} color={color} />
          <MeasureStrip label="球速" unit="kmh" cell={cells.speed} samples={rows.map((r) => r.speedKmh)} domain={domains.speed} color={color} />
          <MeasureStrip
            label="打点の高さ"
            unit="m"
            cell={cells.height}
            samples={rows.map((r) => r.contact?.heightM ?? null)}
            unplaced={rows.filter((r) => r.contact === null).length}
            domain={domains.height}
            color={color}
          />
        </div>
      </div>
    </article>
  );
}

/** Stroke type by contact zone, for the chosen stroke. */
function ZoneSplit({ side, stroke, data, rows }: { side: SideId; stroke: AnalysisStroke; data: ShotScreenData; rows: ShotAnalysisRow[] }) {
  return (
    <div className="flex flex-col gap-2 rounded-2xl border bg-card p-4">
      <p className="text-sm font-medium">打った場所ごとのミス率</p>
      <ul className="flex flex-col divide-y text-sm">
        {CONTACT_ZONES.map((zone) => {
          const miss = data.table[side][shotConditionKey({ stroke, zone })].miss;
          return (
            <li key={zone} className="grid grid-cols-[minmax(0,1fr)_auto] items-center gap-x-2 py-1.5">
              <span className="min-w-0 truncate">{ZONE_LABEL[zone]}</span>
              <span className="font-numeric whitespace-nowrap tabular-nums">{metricText(miss.value, "ratio")}</span>
              <div className="col-span-2"><ShotRateDetails cell={miss} /></div>
            </li>
          );
        })}
      </ul>
      <details className="text-[11px] text-muted-foreground">
        <summary className="cursor-pointer">エリアの判定</summary>
        <p>エリアの判定保留 {rows.filter((r) => r.practicalZone === null).length}本</p>
      </details>
    </div>
  );
}

export function StrokeAnalysis(data: ShotScreenData) {
  const { params, side, set } = useShotParams();
  const stroke = parseParam<AnalysisStroke>(params.get("stroke"), ANALYSIS_STROKES, "forehand");
  const selectedShot = params.get("shot");
  const color = SIDE_COLOR[side];
  const team = sideOf(data, side);

  const sideRows = data.shots.filter((r) => r.hitter.side === side);
  const byStroke = (s: AnalysisStroke) => sideRows.filter((r) => r.stroke === s);
  const classified = sideRows.filter((r) => isAnalysisStroke(r.stroke)).length;
  const unknown = sideRows.filter((r) => r.stroke === null).length;
  const center = sideRows.filter((r) => r.stroke === "volley_center").length;
  const unattributed = unattributedShots(data.shots);
  // One axis per measure for both sides, so switching the pair keeps the scale; it holds the cards' stored means too.
  const domains = measureDomains(
    data.shots,
    (["A", "B"] as const).flatMap((s) => ANALYSIS_STROKES.map((st) => data.table[s][shotConditionKey({ stroke: st })])),
  );
  const detailRows = byStroke(stroke);
  const result = readResultFilter(params);
  const shown = filterByResult(detailRows, result);
  const selectedRow = shown.some((r) => r.id === selectedShot) ? selectedShot : null;

  return (
    <div className="flex flex-col gap-6">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <SidePicker sides={data.sides} side={side} onChange={(v) => set({ side: v === "A" ? null : v, shot: null })} />
      </div>

      <div className="flex flex-col gap-2">
        <MatchCoverage coverage={data.coverage} unattributed={unattributed}>
          <p className="mt-2">{team.label}は5種類に分類 {classified}本、種類不明 {unknown}本、センターボレー {center}本。</p>
        </MatchCoverage>
      </div>

      <section aria-label="種類ごとの比較" className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-5">
        {ANALYSIS_STROKES.map((s) => (
          <StrokeCard
            key={s}
            stroke={s}
            side={side}
            cells={data.table[side][shotConditionKey({ stroke: s })]}
            rows={byStroke(s)}
            selected={s === stroke}
            onSelect={() => set({ stroke: s === "forehand" ? null : s, shot: null })}
            domains={domains}
          />
        ))}
      </section>
      <p className="-mt-3 text-[11px] text-muted-foreground">
        ミス率の帯はどれも0〜100%の同じ目盛りです。球速・打点の高さの点は1本ずつの打球、縦の線は平均です。
      </p>

      <section aria-labelledby="stroke-detail" className="flex flex-col gap-4">
        <div className="flex flex-wrap items-end justify-between gap-3">
          <h3 id="stroke-detail" className="text-base font-semibold">
            {STROKE_LABEL[stroke]}を詳しく見る
          </h3>
          <Segmented
            label="種類を切り替える"
            value={stroke}
            options={ANALYSIS_STROKES.map((s): [AnalysisStroke, string] => [s, STROKE_LABEL[s]])}
            onChange={(v) => set({ stroke: v === "forehand" ? null : v, shot: null })}
          />
        </div>
        <div className="flex">
          <ResultPicker value={result} onChange={(v) => set({ result: v === "all" ? null : v, shot: null })} />
        </div>
        <div className="grid gap-5 lg:grid-cols-[minmax(0,20rem)_minmax(0,1fr)]">
          <div className="flex flex-col gap-2">
            <div className="mx-auto w-full max-w-[18rem] overflow-hidden rounded-2xl bg-court-apron lg:max-w-none">
              <ShotCourt
                side={side}
                shots={shown}
                color={color}
                title={`${team.label}の${STROKE_LABEL[stroke]}の打った場所・通り道・着地点`}
                show={{ trajectory: true, contact: true }}
                selectedId={selectedRow}
                onSelect={(id) => set({ shot: id === selectedRow ? null : id })}
              />
            </div>
            <ShotCourtLegend color={color} trajectory contact />
            <details className="text-[11px] text-muted-foreground">
              <summary className="cursor-pointer">軌道の詳細</summary>
              <p>軌道あり {shown.filter((r) => r.trajectory).length}/{shown.length}本。座標の欠測 {unplacedShots(shown)}本。</p>
            </details>
          </div>
          <div className="flex min-w-0 flex-col gap-4">
            <ZoneSplit side={side} stroke={stroke} data={data} rows={detailRows} />
            <ShotList
              key={`${side}-${stroke}-${result}`}
              matchId={data.matchId}
              shots={shown}
              pointIndex={data.pointIndex}
              playerNames={data.playerNames}
              selectedId={selectedRow}
              onSelect={(id) => set({ shot: id })}
              color={color}
            />
          </div>
        </div>
      </section>
    </div>
  );
}
