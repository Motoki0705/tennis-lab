"use client";

import { useRovingRadios } from "@/components/controls/segmented";
import { CourtOrientationNotice, CourtSvg } from "@/components/court/court-svg";
import { ShotMark } from "@/components/court/shot-mark";
import { CONTACT_ZONES, practicalOutcomeGroup, practicalShotPopulation, ZONE_RANGE, type ShotOutcomeGroup } from "@/lib/contract/shot-analysis";
import type { ContactZone, ShotAnalysisRow, SideId } from "@/lib/contract/types";
import { COURT, facingUp } from "@/lib/court/geometry";
import { cn } from "@/lib/utils";

const FAR_EDGE = COURT.halfLength + COURT.apron.end;
const SIDE_EDGE = COURT.doublesHalfWidth + COURT.apron.side;

export const ZONE_SHORT_LABEL: Record<ContactZone, string> = {
  net_front: "ネット前",
  service_line: "サービスライン",
  midcourt: "中間",
  baseline: "ベースライン",
  behind_baseline: "後方",
};

type ZoneChoice = { selected: ContactZone; onSelect: (zone: ContactZone) => void };

/** Distance from the net to the far edge of a zone's band, clipped to the drawn apron. */
function bandEnd(zone: ContactZone): number {
  return Math.min(ZONE_RANGE[zone].to, FAR_EDGE);
}

/**
 * The contact zones as bands across the near half. They are part of the
 * picture: the chosen band is filled, and a click on a band is a shortcut for
 * the zone radios laid over the court.
 */
function ZoneBands({ selected, onSelect, color }: ZoneChoice & { color: string }) {
  return (
    <g aria-hidden>
      {CONTACT_ZONES.map((zone) => {
        const { from } = ZONE_RANGE[zone];
        const far = bandEnd(zone);
        const active = zone === selected;
        return (
          <g key={zone} onClick={() => onSelect(zone)} className="group cursor-pointer">
            <rect
              x={-SIDE_EDGE}
              y={-far}
              width={2 * SIDE_EDGE}
              height={far - from}
              fill={active ? color : "white"}
              className={active ? "opacity-30" : "opacity-0 transition-opacity group-hover:opacity-10"}
            />
            {active && (
              <rect
                x={-SIDE_EDGE + 0.06}
                y={-far + 0.06}
                width={2 * SIDE_EDGE - 0.12}
                height={far - from - 0.12}
                fill="none"
                stroke="white"
                strokeWidth={0.1}
              />
            )}
          </g>
        );
      })}
      {CONTACT_ZONES.slice(1).map((zone) => (
        <line
          key={zone}
          x1={-SIDE_EDGE}
          x2={SIDE_EDGE}
          y1={-ZONE_RANGE[zone].from}
          y2={-ZONE_RANGE[zone].from}
          stroke="white"
          strokeOpacity={0.45}
          strokeWidth={0.05}
          pointerEvents="none"
        />
      ))}
    </g>
  );
}

/**
 * The zone radios, laid over the full court in HTML so they stay outside the
 * picture's `img` role. Each sits at the left end of its band, in percent of
 * the full court's view box. The chosen zone is a white pill; the keyboard
 * focus is a separate amber outline.
 */
function ZoneRadios({ selected, onSelect }: ZoneChoice) {
  const radio = useRovingRadios(CONTACT_ZONES, selected, onSelect);
  return (
    <div role="radiogroup" aria-label="打った場所のエリア" className="pointer-events-none absolute inset-0">
      {CONTACT_ZONES.map((zone) => {
        const middle = (ZONE_RANGE[zone].from + bandEnd(zone)) / 2;
        const active = zone === selected;
        return (
          <button
            key={zone}
            {...radio(zone)}
            style={{ left: `${(0.2 / (2 * SIDE_EDGE)) * 100}%`, top: `${((middle + FAR_EDGE) / (2 * FAR_EDGE)) * 100}%` }}
            className={cn(
              "pointer-events-auto absolute -translate-y-1/2 rounded-full px-1.5 py-0.5 text-[10px] leading-none whitespace-nowrap transition",
              "outline-none focus-visible:outline-solid focus-visible:outline-[3px] focus-visible:outline-offset-2 focus-visible:outline-amber-300",
              active ? "bg-white font-semibold text-foreground shadow" : "bg-black/45 text-white hover:bg-black/65",
            )}
          >
            {ZONE_SHORT_LABEL[zone]}
          </button>
        );
      })}
    </div>
  );
}

function Trajectory({ row, side, color, emphasis }: { row: ShotAnalysisRow; side: SideId; color: string; emphasis: "normal" | "selected" | "dimmed" }) {
  if (!row.trajectory) return null;
  const estimated = row.trajectory.sourceKind === "estimated";
  return (
    <g opacity={emphasis === "dimmed" ? 0.1 : emphasis === "selected" ? 1 : 0.38} pointerEvents="none">
      {row.trajectory.segments.map((segment, i) => (
        <polyline
          key={i}
          points={segment.map(([, x, y]) => {
            const p = facingUp(side, x, y);
            return `${p.x},${p.y}`;
          }).join(" ")}
          fill="none"
          stroke={emphasis === "selected" ? "white" : color}
          strokeWidth={emphasis === "selected" ? 0.16 : 0.06}
          strokeDasharray={estimated ? "0.3 0.2" : undefined}
          strokeLinecap="round"
          strokeLinejoin="round"
        />
      ))}
    </g>
  );
}

/** Mark shape of a shot: the outcome as the miss rate counts it. */
const MARK: Record<ShotOutcomeGroup, "in" | "out" | "unknown"> = { legal: "in", miss: "out", unresolved: "unknown" };

/**
 * Each shot is turned to face up the screen using its own hitting side.
 * The marks use the outcomes adopted by the miss rates. With `zones`, the contact
 * zones of the hitting half can be chosen on the court, by radios laid over it.
 */
export function ShotCourt({
  shots,
  color,
  title,
  half = "full",
  show,
  selectedId = null,
  onSelect,
  zones,
}: {
  shots: ShotAnalysisRow[];
  color: string;
  title: string;
  half?: "full" | "far";
  show: { trajectory: boolean; contact: boolean };
  selectedId?: string | null;
  onSelect?: (id: string) => void;
  zones?: ZoneChoice;
}) {
  if (zones && half !== "full") throw new Error("Contact zones can only be chosen on the full court.");
  const emphasis = (row: ShotAnalysisRow) => (selectedId === null ? "normal" : row.id === selectedId ? "selected" : "dimmed");
  const ordered = selectedId === null ? shots : [...shots.filter((s) => s.id !== selectedId), ...shots.filter((s) => s.id === selectedId)];
  const placed = ordered.flatMap((row) => {
    const side = practicalShotPopulation(row)?.side;
    return side ? [{ row, side }] : [];
  });
  const court = (
    <CourtSvg title={title} half={half}>
      {zones && <ZoneBands selected={zones.selected} onSelect={zones.onSelect} color={color} />}
      {show.trajectory && placed.map(({ row, side }) => <Trajectory key={row.id} row={row} side={side} color={color} emphasis={emphasis(row)} />)}
      {placed.map(({ row, side }) => {
        const state = emphasis(row);
        const landing = row.landing && facingUp(side, row.landing.x, row.landing.y);
        const contact = show.contact && row.contact ? facingUp(side, row.contact.x, row.contact.y) : null;
        const lastSegment = row.trajectory?.segments.at(-1);
        const lastPoint = lastSegment?.at(-1);
        // A ball stopped by the net has no landing; its mark goes where its path ends.
        const netEnd = !landing && row.outcome.result === "net_error" && lastPoint ? facingUp(side, lastPoint[1], lastPoint[2]) : null;
        const target = landing ?? netEnd ?? contact;
        if (!target) return null;
        const call = MARK[practicalOutcomeGroup(row.practicalOutcome)];
        const r = half === "far" ? 0.3 : state === "selected" ? 0.32 : 0.22;
        return (
          <g
            key={row.id}
            onClick={onSelect ? () => onSelect(row.id) : undefined}
            className={onSelect ? "cursor-pointer" : undefined}
            aria-hidden
          >
            {onSelect && <circle cx={target.x} cy={target.y} r={0.7} fill="transparent" />}
            {contact && (
              <ShotMark x={contact.x} y={contact.y} color={color} call="contact" estimated={row.hitter.status !== "confirmed"} r={0.16} dimmed={state === "dimmed"} />
            )}
            {landing && row.landing && (
              <ShotMark
                x={landing.x}
                y={landing.y}
                color={color}
                call={call}
                estimated={row.landing.source === "estimated"}
                r={r}
                dimmed={state === "dimmed"}
              />
            )}
            {netEnd && <ShotMark x={netEnd.x} y={netEnd.y} color={color} call={call} estimated={false} r={r * 0.8} dimmed={state === "dimmed"} />}
          </g>
        );
      })}
    </CourtSvg>
  );
  return (
    <>
      {zones ? <div className="relative">{court}<ZoneRadios {...zones} /></div> : court}
      <CourtOrientationNotice count={ordered.length - placed.length} />
    </>
  );
}
