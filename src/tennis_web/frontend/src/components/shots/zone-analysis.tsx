"use client";

import { MetricText, RatioTrack } from "@/components/metrics/metric-value";
import {
  ANALYSIS_STROKES,
  CONTACT_ZONES,
  practicalShotPopulation,
  rowsUnder,
  shotConditionKey,
  ZONE_LABEL,
  ZONE_RANGE,
} from "@/lib/contract/shot-analysis";
import type { AnalysisStroke, ContactZone } from "@/lib/contract/types";
import { SIDE_COLOR, STROKE_LABEL } from "@/lib/format";
import { parseParam, RADIO_FOCUS, useRovingRadios } from "@/components/controls/segmented";
import { cn } from "@/lib/utils";
import { MeasureStrip, measureDomains } from "./measure-strip";
import { MissSummary, ShotRateDetails } from "./miss-summary";
import { ShotCourt } from "./shot-court";
import { ShotList } from "./shot-list";
import {
  filterByResult,
  MatchCoverage,
  readResultFilter,
  ResultPicker,
  ShotCourtLegend,
  ShotSubjectPicker,
  unattributedShots,
  unplacedShots,
  useShotParams,
  type ShotScreenData,
} from "./shot-screen";

const DEFAULT_ZONE: ContactZone = "baseline";

function zoneRange(zone: ContactZone): string {
  const { from, to } = ZONE_RANGE[zone];
  return Number.isFinite(to) ? `ネットから ${from.toFixed(1)}〜${to.toFixed(1)} m` : `ネットから ${from.toFixed(1)} m より後ろ`;
}

export function ZoneAnalysis(data: ShotScreenData) {
  const selection = useShotParams(data);
  const { params, side, set, subject, label, rows: sideRows, cells: table } = selection;
  const zone = parseParam<ContactZone>(params.get("zone"), CONTACT_ZONES, DEFAULT_ZONE);
  const stroke = parseParam<AnalysisStroke | "all">(params.get("stroke"), ["all", ...ANALYSIS_STROKES], "all");
  const selectedShot = params.get("shot");
  const color = side === null ? "var(--primary)" : SIDE_COLOR[side];
  const inZone = (z: ContactZone) => sideRows.filter((r) => r.practicalZone === z);
  const unzoned = sideRows.filter((r) => r.practicalZone === null).length;
  const estimatedZones = sideRows.filter((r) => r.zone === null && r.practicalZone !== null).length;
  const unattributed = unattributedShots(data.shots);
  const zoneRows = inZone(zone);
  const rows = stroke === "all" ? zoneRows : rowsUnder(zoneRows, subject, { stroke });
  const zoneStrokes = zoneRows.map((row) => practicalShotPopulation(row)?.stroke ?? null);
  const cells = table[shotConditionKey({ zone, stroke: stroke === "all" ? undefined : stroke })];
  // Keep the scale fixed across zones and subjects, including saved means without a drawable row.
  const domains = measureDomains(
    data.shots,
    Object.values(data.table).flatMap((values) => CONTACT_ZONES.map((z) => values[shotConditionKey({ zone: z })])),
  );
  const result = readResultFilter(params);
  const shown = filterByResult(rows, result);
  const selectedRow = shown.some((r) => r.id === selectedShot) ? selectedShot : null;
  const chooseZone = (z: ContactZone) => set({ zone: z === DEFAULT_ZONE ? null : z, shot: null });
  const zoneRadio = useRovingRadios(CONTACT_ZONES, zone, chooseZone);

  return (
    <div className="flex flex-col gap-6">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <ShotSubjectPicker data={data} selection={selection} />
      </div>

      <div className="flex flex-col gap-2">
        <MatchCoverage coverage={data.coverage} unattributed={unattributed}>
          <p className="mt-2">
            {label}はエリア割当 {sideRows.length - unzoned}本（代表座標で割当 {estimatedZones}本）、判定保留 {unzoned}本。
          </p>
        </MatchCoverage>
      </div>

      <div className="flex flex-wrap items-end gap-3">
        <label className="flex flex-col gap-1.5 text-xs font-medium text-muted-foreground">
          ショットの種類
          <select className="min-h-9 rounded-lg border bg-card px-2 text-sm text-foreground"
            value={stroke} onChange={(event) => set({ stroke: event.target.value === "all" ? null : event.target.value, shot: null })}>
            <option value="all">すべて</option>
            {ANALYSIS_STROKES.map((type) => <option key={type} value={type}>{STROKE_LABEL[type]}</option>)}
          </select>
        </label>
        <ResultPicker value={result} onChange={(v) => set({ result: v === "all" ? null : v, shot: null })} />
      </div>
      <div className="grid gap-6 lg:grid-cols-[minmax(0,20rem)_minmax(0,1fr)]">
        <div className="flex flex-col gap-2">
          <div className="mx-auto w-full max-w-[18rem] overflow-hidden rounded-2xl bg-court-apron lg:max-w-none">
            <ShotCourt
              shots={shown}
              color={color}
              title={`${label}が${ZONE_LABEL[zone]}から打ったボールの通り道と着地点`}
              show={{ trajectory: true, contact: true }}
              selectedId={selectedRow}
              onSelect={(id) => set({ shot: id === selectedRow ? null : id })}
              zones={{ selected: zone, onSelect: chooseZone }}
            />
          </div>
          <p className="text-[11px] text-muted-foreground">
            手前のコートの帯か、帯の名前を押すとエリアを選べます。名前は矢印キーでも選べます。
            {label}が下から上へ打つ向きにそろえています。
          </p>
          <ShotCourtLegend color={color} trajectory contact />
          {unplacedShots(shown) > 0 && (
            <details className="text-[11px] text-muted-foreground">
              <summary className="cursor-pointer">座標の欠測</summary>
              <p>図に出せる座標がない打球 {unplacedShots(shown)}本</p>
            </details>
          )}
        </div>

        <div className="flex min-w-0 flex-col gap-4">
          <div className="flex flex-col gap-2 rounded-2xl border bg-card p-4">
            <p className="text-sm font-medium">エリアごとのミス率</p>
            <div role="radiogroup" aria-label="エリアを選ぶ" className="flex flex-col">
              {CONTACT_ZONES.map((z) => {
                const miss = table[shotConditionKey({ zone: z })].miss;
                const active = z === zone;
                return (
                  <button
                    key={z}
                    {...zoneRadio(z)}
                    className={cn(
                      "grid grid-cols-[minmax(0,1fr)_auto] items-center gap-x-3 gap-y-1.5 rounded-lg px-2 py-2 text-left text-sm transition sm:grid-cols-[minmax(0,13rem)_minmax(0,1fr)_auto]",
                      RADIO_FOCUS,
                      active ? "bg-muted font-medium" : "hover:bg-muted/60",
                    )}
                  >
                    <span className="col-span-2 min-w-0 sm:col-span-1">{ZONE_LABEL[z]}</span>
                    <span>{miss.value.kind !== "unavailable" && <RatioTrack value={miss.value} color={color} />}</span>
                    <span className="font-numeric min-w-14 text-right whitespace-nowrap tabular-nums"><MetricText cell={miss} unit="ratio" /></span>
                  </button>
                );
              })}
            </div>
          </div>

          <section aria-labelledby="zone-detail" className="flex flex-col gap-4 rounded-2xl border bg-card p-4">
            <div>
              <h3 id="zone-detail" className="text-base font-semibold">
                {ZONE_LABEL[zone]}から打ったショット
              </h3>
              <p className="text-xs text-muted-foreground">{zoneRange(zone)}</p>
            </div>
            <div className="grid gap-5 md:grid-cols-2">
              <MissSummary cells={cells} color={color} />
              <div className="flex flex-col gap-3">
                <MeasureStrip
                  label="球速"
                  unit="kmh"
                  cell={cells.speed}
                  samples={rows.map((r) => r.speedKmh)}
                  domain={domains.speed}
                  color={color}
                />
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
            <div className="flex flex-col gap-1">
              <p className="text-sm font-medium">このエリアでの種類ごとのミス率</p>
              <ul className="flex flex-col divide-y text-sm">
                {ANALYSIS_STROKES.map((stroke) => {
                  const miss = table[shotConditionKey({ stroke, zone })].miss;
                  return (
                    <li key={stroke} className="grid grid-cols-[minmax(0,1fr)_auto] items-center gap-x-2 py-1.5">
                      <span className="min-w-0 truncate">{STROKE_LABEL[stroke]}</span>
                      <span className="font-numeric whitespace-nowrap tabular-nums"><MetricText cell={miss} unit="ratio" /></span>
                      <div className="col-span-2"><ShotRateDetails cell={miss} /></div>
                    </li>
                  );
                })}
              </ul>
              <details className="text-[11px] text-muted-foreground">
                <summary className="cursor-pointer">種類の判定</summary>
                <p>種類不明 {zoneStrokes.filter((kind) => kind === null).length}本、センターボレー {zoneStrokes.filter((kind) => kind === "volley_center").length}本。</p>
              </details>
            </div>
          </section>
        </div>
      </div>

      <section aria-labelledby="zone-shots" className="flex flex-col gap-3">
        <h3 id="zone-shots" className="text-base font-semibold">
          {ZONE_LABEL[zone]}から打ったショットの一覧
        </h3>
        <ShotList
          key={`${subject}-${zone}-${stroke}-${result}`}
          matchId={data.matchId}
          shots={shown}
          pointIndex={data.pointIndex}
          selectedId={selectedRow}
          onSelect={(id) => set({ shot: id })}
          color={color}
        />
      </section>
    </div>
  );
}
