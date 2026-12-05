"use client";

import { RatioTrack } from "@/components/metrics/metric-value";
import {
  ANALYSIS_STROKES,
  CONTACT_ZONES,
  shotConditionKey,
  ZONE_LABEL,
  ZONE_RANGE,
} from "@/lib/contract/shot-analysis";
import type { ContactZone, ShotAnalysisRow } from "@/lib/contract/types";
import { metricText, SIDE_COLOR, sideOf, STROKE_LABEL } from "@/lib/format";
import { parseParam, RADIO_FOCUS, useRovingRadios } from "@/components/controls/segmented";
import { cn } from "@/lib/utils";
import { MeasureStrip, measureDomain } from "./measure-strip";
import { FewShotsBadge, MissSummary, RateCounts, ShotKindBadge, ShotKindLegend } from "./miss-summary";
import { ShotCourt } from "./shot-court";
import { ShotList } from "./shot-list";
import {
  filterByResult,
  HeldNote,
  MatchCoverage,
  readResultFilter,
  ResultPicker,
  ShotCourtLegend,
  SidePicker,
  unattributedShots,
  useShotParams,
  type ShotScreenData,
} from "./shot-screen";

const DEFAULT_ZONE: ContactZone = "baseline";

function zoneRange(zone: ContactZone): string {
  const { from, to } = ZONE_RANGE[zone];
  return Number.isFinite(to) ? `ネットから ${from.toFixed(1)}〜${to.toFixed(1)} m` : `ネットから ${from.toFixed(1)} m より後ろ`;
}

export function ZoneAnalysis(data: ShotScreenData) {
  const { params, side, set } = useShotParams();
  const zone = parseParam<ContactZone>(params.get("zone"), CONTACT_ZONES, DEFAULT_ZONE);
  const selectedShot = params.get("shot");
  const color = SIDE_COLOR[side];
  const team = sideOf(data, side);

  const sideRows = data.shots.filter((r) => r.hitter.side === side);
  const inZone = (z: ContactZone) => sideRows.filter((r) => r.zone === z);
  const counts = Object.fromEntries(CONTACT_ZONES.map((z) => [z, inZone(z).length])) as Record<ContactZone, number>;
  const unzoned = sideRows.filter((r) => r.zone === null);
  const unattributed = unattributedShots(data.shots);
  const rows: ShotAnalysisRow[] = inZone(zone);
  const cells = data.table[side][shotConditionKey({ zone })];
  const result = readResultFilter(params);
  const shown = filterByResult(rows, result);
  const selectedRow = shown.some((r) => r.id === selectedShot) ? selectedShot : null;
  const chooseZone = (z: ContactZone) => set({ zone: z === DEFAULT_ZONE ? null : z, shot: null });
  const zoneRadio = useRovingRadios(CONTACT_ZONES, zone, chooseZone);

  return (
    <div className="flex flex-col gap-6">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <SidePicker sides={data.sides} side={side} onChange={(v) => set({ side: v === "A" ? null : v, shot: null })} />
        <ShotKindLegend />
      </div>
      <HeldNote />

      <div className="flex flex-col gap-2">
        <p className="text-sm">
          <span className="font-medium">{team.label}</span>のサーブ以外の打球 <span className="font-numeric font-semibold">{sideRows.length}</span>本のうち、
          打った場所のエリアがわかったのは <span className="font-numeric font-semibold">{sideRows.length - unzoned.length}</span>本です。
          <span className="text-muted-foreground">
            エリアがわからない{unzoned.length}本はどのエリアにも入れていません。種類がわからない打球とセンターボレーは、エリア別には入れています。
            打ったペアがわからない{unattributed}本は、どちらのペアにも入れていません。
          </span>
        </p>
        <MatchCoverage coverage={data.coverage} unattributed={unattributed} />
      </div>

      <div className="flex">
        <ResultPicker rows={rows} value={result} onChange={(v) => set({ result: v === "all" ? null : v, shot: null })} />
      </div>
      <div className="grid gap-6 lg:grid-cols-[minmax(0,20rem)_minmax(0,1fr)]">
        <div className="flex flex-col gap-2">
          <div className="mx-auto w-full max-w-[18rem] overflow-hidden rounded-2xl bg-court-apron lg:max-w-none">
            <ShotCourt
              side={side}
              shots={shown}
              color={color}
              title={`${team.label}が${ZONE_LABEL[zone]}から打ったボールの通り道と着地点`}
              show={{ trajectory: true, contact: true }}
              selectedId={selectedRow}
              onSelect={(id) => set({ shot: id === selectedRow ? null : id })}
              zones={{ counts, selected: zone, onSelect: chooseZone }}
            />
          </div>
          <p className="text-[11px] text-muted-foreground">
            手前のコートの帯か、帯の名前を押すとエリアを選べます。名前は矢印キーでも選べます。{team.label}が下から上へ打つ向きにそろえています。
          </p>
          <ShotCourtLegend color={color} trajectory contact />
        </div>

        <div className="flex min-w-0 flex-col gap-4">
          <div className="flex flex-col gap-2 rounded-2xl border bg-card p-4">
            <p className="text-sm font-medium">エリアごとのミス率</p>
            <div role="radiogroup" aria-label="エリアを選ぶ" className="flex flex-col">
              {CONTACT_ZONES.map((z) => {
                const miss = data.table[side][shotConditionKey({ zone: z })].miss;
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
                    <span className="min-w-0">
                      <span className="block truncate">{ZONE_LABEL[z]}</span>
                      <RateCounts cell={miss} rows={inZone(z)} className="text-[11px]" />
                    </span>
                    {/* On a phone the bar takes its own row under the name and the value. */}
                    <span className="order-last col-span-2 sm:order-none sm:col-span-1">
                      {miss.value.kind !== "unavailable" && <RatioTrack value={miss.value} color={color} />}
                    </span>
                    <span className="flex items-center gap-1.5">
                      <span className="font-numeric w-14 text-right tabular-nums">{metricText(miss.value, "ratio")}</span>
                      <FewShotsBadge value={miss.value} />
                      <ShotKindBadge kind={miss.value.kind} />
                    </span>
                  </button>
                );
              })}
            </div>
          </div>

          <section aria-labelledby="zone-detail" className="flex flex-col gap-4 rounded-2xl border bg-card p-4">
            <div>
              <h3 id="zone-detail" className="text-base font-semibold">
                {ZONE_LABEL[zone]}から打ったショット
                <span className="font-numeric ml-2 text-sm font-normal text-muted-foreground">{rows.length}本</span>
              </h3>
              <p className="text-xs text-muted-foreground">{zoneRange(zone)}</p>
            </div>
            <div className="grid gap-5 md:grid-cols-2">
              <MissSummary cells={cells} rows={rows} color={color} />
              <div className="flex flex-col gap-3">
                <MeasureStrip
                  label="球速"
                  unit="kmh"
                  cell={cells.speed}
                  samples={rows.map((r) => r.speedKmh)}
                  domain={measureDomain(data.shots.map((r) => r.speedKmh), 20)}
                  color={color}
                />
                <MeasureStrip
                  label="打点の高さ"
                  unit="m"
                  cell={cells.height}
                  samples={rows.map((r) => r.contact?.heightM ?? null)}
                  domain={measureDomain(data.shots.map((r) => r.contact?.heightM ?? null), 0.5, 0)}
                  color={color}
                />
              </div>
            </div>
            <div className="flex flex-col gap-1">
              <p className="text-sm font-medium">このエリアでの種類ごとのミス率</p>
              <ul className="flex flex-col divide-y text-sm">
                {ANALYSIS_STROKES.map((stroke) => {
                  const miss = data.table[side][shotConditionKey({ stroke, zone })].miss;
                  return (
                    <li key={stroke} className="grid grid-cols-[minmax(0,1fr)_auto_auto] items-center gap-x-2 py-1.5">
                      <span className="min-w-0">
                        <span className="block truncate">{STROKE_LABEL[stroke]}</span>
                        <RateCounts cell={miss} rows={rows.filter((r) => r.stroke === stroke)} className="text-[11px]" />
                      </span>
                      <span className="font-numeric tabular-nums">{metricText(miss.value, "ratio")}</span>
                      <span className="flex items-center gap-1">
                        <FewShotsBadge value={miss.value} />
                        <ShotKindBadge kind={miss.value.kind} />
                      </span>
                    </li>
                  );
                })}
              </ul>
              <p className="text-[11px] text-muted-foreground">
                このエリアの種類がわからない{rows.filter((r) => r.stroke === null).length}本とセンターボレー
                {rows.filter((r) => r.stroke === "volley_center").length}本は、種類ごとの行に入っていません。
              </p>
            </div>
          </section>
        </div>
      </div>

      <section aria-labelledby="zone-shots" className="flex flex-col gap-3">
        <h3 id="zone-shots" className="text-base font-semibold">
          {ZONE_LABEL[zone]}から打ったショットの一覧
        </h3>
        <ShotList
          key={`${side}-${zone}-${result}`}
          matchId={data.matchId}
          shots={shown}
          pointIndex={data.pointIndex}
          playerNames={data.playerNames}
          selectedId={selectedRow}
          onSelect={(id) => set({ shot: id })}
          color={color}
        />
      </section>
    </div>
  );
}
