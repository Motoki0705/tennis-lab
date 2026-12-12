"use client";

import { useMatchHref } from "@/components/match/match-link";
import { reasonLabel } from "@/lib/contract/statistics-copy";
import { useRouter } from "next/navigation";
import { useState } from "react";

import { Segmented } from "@/components/controls/segmented";
import { SideChip } from "@/components/match/side-chip";
import { EstimateMark } from "@/components/metrics/metric-value";
import { PositionView } from "@/components/viz3d/position-view";
import { playerSubject, subjectPlayer, type MetricSubject } from "@/lib/contract/metric-subject";
import type { PositionZoneGroup, PositionZoneSubject } from "@/lib/contract/position-analysis";
import { POSITION_PHASES, POSITION_ZONES, type MetricValue, type PlayerRef, type PositionPhase } from "@/lib/contract/types";
import { metricText } from "@/lib/format";
import { matchPath } from "@/lib/navigation/analysis-tabs";
import { POSITION_PHASE_LABEL, POSITION_ZONE_LABEL } from "@/lib/position-labels";
import type { PositionViewData } from "@/lib/viz3d/adapters";
import type { CourtSide } from "@/lib/viz3d/side";

const GROUPS = [
  { id: "won", label: "得点したポイント" },
  { id: "lost", label: "失点したポイント" },
];
const PHASE_OPTIONS = POSITION_PHASES.map((phase) => [phase, POSITION_PHASE_LABEL[phase]] as const);

export function PositionScreen({ matchId, views, zoneTable, sideLabels, players }: {
  matchId: string;
  views: Record<"all" | MetricSubject, Record<PositionPhase, PositionViewData>>;
  zoneTable: Record<PositionPhase, PositionZoneSubject[]>;
  sideLabels: Record<CourtSide, string>;
  players: PlayerRef[];
}) {
  const [phase, setPhase] = useState<PositionPhase>("serve_contact");
  const [subject, setSubject] = useState<"all" | MetricSubject>("all");
  const router = useRouter();
  const matchHref = useMatchHref();
  const { samples, missing, outcomeMissing } = views[subject][phase];
  const options = [
    { id: "all", label: "両ペア" },
    { id: "A", label: sideLabels.A },
    { id: "B", label: sideLabels.B },
    ...players.map(({ id, displayName }) => ({ id: playerSubject(id), label: displayName })),
  ] as const;
  const shown = zoneTable[phase].filter((group) => subject === "all"
    ? subjectPlayer(group.subject) === null
    : group.subject === subject);

  return (
    <div className="flex min-w-0 flex-col gap-6">
      <section aria-label="位置の分布" className="flex min-w-0 flex-col gap-4 rounded-2xl border bg-card p-3 sm:p-5">
        <div className="flex flex-wrap items-end gap-3">
          <label className="flex flex-col gap-1.5 text-xs font-medium text-muted-foreground">
            集計対象
            <select className="min-h-9 max-w-full rounded-lg border bg-card px-2.5 text-sm text-foreground"
              value={subject} onChange={(event) => setSubject(options.find(({ id }) => id === event.target.value)?.id ?? "all")}>
              {options.map(({ id, label }) => <option key={id} value={id}>{label}</option>)}
            </select>
          </label>
          <Segmented label="局面" value={phase} options={PHASE_OPTIONS} onChange={setPhase} />
        </div>
        <PositionView
          key={subject}
          title={`${POSITION_PHASE_LABEL[phase]}の選手位置`}
          samples={samples}
          groups={GROUPS}
          missing={missing}
          sideLabels={sideLabels}
          onOpenPoint={(pointId) => router.push(matchHref(`${matchPath(matchId, "points")}?point=${encodeURIComponent(pointId)}`))}
        />
        {outcomeMissing.length > 0 && (
          <details className="text-xs text-muted-foreground">
            <summary className="w-fit cursor-pointer py-1 font-medium">得失点を割り当てられなかった位置</summary>
            <ul className="mt-1 list-disc space-y-1 pl-5">
              {outcomeMissing.map(({ reason, count }) => <li key={reason}>{reason} {count}点</li>)}
            </ul>
          </details>
        )}
      </section>
      <section aria-labelledby="position-zone-heading" className="space-y-3">
        <div>
          <h3 id="position-zone-heading" className="text-base font-semibold">エリア別の位置割合</h3>
          <p className="text-sm text-muted-foreground">エリアを判定できた位置に占める割合です（参考値）。</p>
        </div>
        <div className="grid gap-3 md:grid-cols-2">
          {shown.map((group) => <ZoneShares key={group.subject} group={group}
            label={options.find(({ id }) => id === group.subject)!.label} />)}
        </div>
      </section>
    </div>
  );
}

function ZoneShares({ group, label }: { group: PositionZoneSubject; label: string }) {
  const { subject, won, lost } = group;
  return (
    <div className="min-w-0 rounded-2xl border bg-card px-3 py-4 sm:px-4">
      <h4 className="flex items-center gap-2 text-sm font-semibold">
        {(subject === "A" || subject === "B") && <SideChip side={subject} />} {label}
      </h4>
      <table aria-label={`${label}のエリア別の位置割合`} className="mt-2 w-full text-left text-sm">
        <thead className="text-xs text-muted-foreground">
          <tr>
            <th scope="col" className="py-2 font-medium">エリア</th>
            <th scope="col" className="px-2 py-2 text-right font-medium whitespace-nowrap">得点時</th>
            <th scope="col" className="py-2 text-right font-medium whitespace-nowrap">失点時</th>
          </tr>
        </thead>
        <tbody>
          {POSITION_ZONES.map((zone) => (
            <tr key={zone} className="border-t">
              <th scope="row" className="py-2.5 pr-2 text-xs font-medium sm:text-sm">{POSITION_ZONE_LABEL[zone]}</th>
              <td className="px-2 py-2.5 text-right font-semibold tabular-nums"><ZoneValue {...won.shares[zone]} /></td>
              <td className="py-2.5 text-right font-semibold tabular-nums"><ZoneValue {...lost.shares[zone]} /></td>
            </tr>
          ))}
        </tbody>
      </table>
      <details className="mt-2 border-t pt-2 text-xs text-muted-foreground">
        <summary className="w-fit cursor-pointer py-1 font-medium">集計の内訳</summary>
        <ZonePopulation label="得点時" group={won} />
        <ZonePopulation label="失点時" group={lost} />
      </details>
    </div>
  );
}

function ZoneValue({ value, estimatedInputCount }: { value: MetricValue; estimatedInputCount: number }) {
  return (
    <>
      {value.kind === "unavailable"
        ? <span className="font-normal text-muted-foreground"><span aria-hidden>—</span><span className="sr-only">算出できません</span></span>
        : metricText(value, "ratio")}
      <EstimateMark count={estimatedInputCount} />
    </>
  );
}

function ZonePopulation({ label, group }: { label: string; group: PositionZoneGroup }) {
  const missing = Object.entries(group.unknownByReason);
  return (
    <div className="mt-2">
      <p className="tabular-nums">{label}　エリア判定済み {group.denominator} / 対象 {group.candidateCount} 枠</p>
      {missing.length > 0 && (
        <ul className="mt-1 list-disc space-y-1 pl-5">
          {missing.map(([reason, count]) => <li key={reason}>{reasonLabel(reason)} {count}枠</li>)}
        </ul>
      )}
    </div>
  );
}
