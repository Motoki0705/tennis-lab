"use client";

import { useRef, type KeyboardEvent } from "react";

import { CourtSvg } from "@/components/court/court-svg";
import { ShotMark } from "@/components/court/shot-mark";
import { CONTACT_ZONES, shotOutcomeGroup, ZONE_RANGE, type ShotOutcomeGroup } from "@/lib/contract/shot-analysis";
import type { ContactZone, ShotAnalysisRow, SideId } from "@/lib/contract/types";
import { COURT, facingUp } from "@/lib/court/geometry";

const FAR_EDGE = COURT.halfLength + COURT.apron.end;
const SIDE_EDGE = COURT.doublesHalfWidth + COURT.apron.side;

export const ZONE_SHORT_LABEL: Record<ContactZone, string> = {
  net_front: "ネット前",
  service_line: "サービスライン",
  midcourt: "中間",
  baseline: "ベースライン",
  behind_baseline: "後方",
};

/** Upright text at a court position inside the flipped court group. */
function CourtText({ x, y, children, size = 0.6, anchor = "start", className }: {
  x: number;
  y: number;
  children: React.ReactNode;
  size?: number;
  anchor?: "start" | "middle" | "end";
  className?: string;
}) {
  return (
    <text x={x} y={-y} transform="scale(1,-1)" fontSize={size} textAnchor={anchor} dominantBaseline="central" className={className}>
      {children}
    </text>
  );
}

function ZoneBands({
  counts,
  selected,
  onSelect,
  color,
}: {
  counts: Record<ContactZone, number>;
  selected: ContactZone;
  onSelect: (zone: ContactZone) => void;
  color: string;
}) {
  const bands = useRef<(SVGGElement | null)[]>([]);
  // Arrow keys move the choice and the focus together, as in any radio group.
  const onKey = (zone: ContactZone) => (event: KeyboardEvent) => {
    const i = CONTACT_ZONES.indexOf(zone);
    const step = { ArrowUp: -1, ArrowLeft: -1, ArrowDown: 1, ArrowRight: 1 }[event.key];
    if (event.key === "Enter" || event.key === " ") onSelect(zone);
    else if (step !== undefined) {
      const next = (i + step + CONTACT_ZONES.length) % CONTACT_ZONES.length;
      onSelect(CONTACT_ZONES[next]);
      bands.current[next]?.focus();
    } else return;
    event.preventDefault();
  };
  return (
    <g role="radiogroup" aria-label="打った場所のエリア">
      {CONTACT_ZONES.map((zone, i) => {
        const { from, to } = ZONE_RANGE[zone];
        const far = Math.min(to, FAR_EDGE);
        const active = zone === selected;
        return (
          <g
            key={zone}
            ref={(el) => {
              bands.current[i] = el;
            }}
            role="radio"
            aria-checked={active}
            aria-label={`${ZONE_SHORT_LABEL[zone]}、${counts[zone]}本`}
            tabIndex={active ? 0 : -1}
            onClick={() => onSelect(zone)}
            onKeyDown={onKey(zone)}
            className="group cursor-pointer outline-none"
          >
            <rect
              x={-SIDE_EDGE}
              y={-far}
              width={2 * SIDE_EDGE}
              height={far - from}
              fill={active ? color : "white"}
              className={active ? "opacity-30" : "opacity-0 transition-opacity group-hover:opacity-10 group-focus-visible:opacity-15"}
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

/** Approximate text width in metres: full-width characters take 1 em, others about 0.6 em. */
function labelWidth(text: string, size: number): number {
  return [...text].reduce((w, ch) => w + (/[\u0020-\u007e]/.test(ch) ? 0.6 : 1) * size, 0);
}

/** Zone names drawn above the shots so they stay readable; the bands below take the clicks. */
function ZoneLabels({ counts, selected }: { counts: Record<ContactZone, number>; selected: ContactZone }) {
  return (
    <g pointerEvents="none" aria-hidden>
      {CONTACT_ZONES.map((zone) => {
        const { from, to } = ZONE_RANGE[zone];
        const middle = (from + Math.min(to, FAR_EDGE)) / 2;
        const active = zone === selected;
        const label = `${ZONE_SHORT_LABEL[zone]} ${counts[zone]}本`;
        return (
          <g key={zone}>
            <rect
              x={-SIDE_EDGE + 0.2}
              y={-middle - 0.4}
              width={labelWidth(label, 0.5) + 0.4}
              height={0.8}
              rx={0.4}
              fill={active ? "white" : "rgb(0 0 0 / 0.45)"}
            />
            <CourtText x={-SIDE_EDGE + 0.4} y={-middle} size={0.5} className={active ? "fill-foreground font-semibold" : "fill-white"}>
              {label}
            </CourtText>
          </g>
        );
      })}
    </g>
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
 * Court view of analysed shots from one side, turned so that side hits up the
 * screen: 2D flight paths, landing marks and contact marks. The marks show the
 * outcome the miss rates use, not the raw line call. With `zones`, the contact
 * zones of the hitting half can be chosen on the court.
 */
export function ShotCourt({
  side,
  shots,
  color,
  title,
  half = "full",
  show,
  selectedId = null,
  onSelect,
  zones,
}: {
  side: SideId;
  shots: ShotAnalysisRow[];
  color: string;
  title: string;
  half?: "full" | "far";
  show: { trajectory: boolean; contact: boolean };
  selectedId?: string | null;
  onSelect?: (id: string) => void;
  zones?: { counts: Record<ContactZone, number>; selected: ContactZone; onSelect: (zone: ContactZone) => void };
}) {
  const emphasis = (row: ShotAnalysisRow) => (selectedId === null ? "normal" : row.id === selectedId ? "selected" : "dimmed");
  const ordered = selectedId === null ? shots : [...shots.filter((s) => s.id !== selectedId), ...shots.filter((s) => s.id === selectedId)];
  return (
    <CourtSvg title={title} half={half}>
      {zones && <ZoneBands {...zones} color={color} />}
      {show.trajectory && ordered.map((row) => <Trajectory key={row.id} row={row} side={side} color={color} emphasis={emphasis(row)} />)}
      {ordered.map((row) => {
        const state = emphasis(row);
        const landing = row.landing && facingUp(side, row.landing.x, row.landing.y);
        const contact = show.contact && row.contact ? facingUp(side, row.contact.x, row.contact.y) : null;
        const lastSegment = row.trajectory?.segments.at(-1);
        const lastPoint = lastSegment?.at(-1);
        // A ball stopped by the net has no landing; its mark goes where its path ends.
        const netEnd = !landing && row.outcome.result === "net_error" && lastPoint ? facingUp(side, lastPoint[1], lastPoint[2]) : null;
        const target = landing ?? netEnd ?? contact;
        if (!target) return null;
        const call = MARK[shotOutcomeGroup(row.outcome)];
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
      {zones && <ZoneLabels counts={zones.counts} selected={zones.selected} />}
    </CourtSvg>
  );
}
