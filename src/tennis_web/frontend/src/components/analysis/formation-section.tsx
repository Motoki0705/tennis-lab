"use client";

import { useState } from "react";

import { CourtSvg } from "@/components/court/court-svg";
import { Button } from "@/components/ui/button";
import {
  COURSE_LABEL, type FormationAnalysis, type FormationGroup, formationKeyText, formationLabels, type FramePoint, type Lateral, LATERALS,
} from "@/lib/analysis/formation";
import type { PlayerCard } from "@/lib/analysis/players";
import { chosenPart } from "@/lib/analysis/section-parts";
import { shareText } from "@/lib/analysis/small-sample";
import { SIDE_COLOR } from "@/lib/format";
import { cn } from "@/lib/utils";

import type { SectionProps } from "./match-analysis";
import { AnalysisSection, CHOSEN, EmptyNote, PART, PartRow, SURFACE } from "./section";

const FIRST = 4;
/** The mini court: the doubles court, the room behind the baselines where players stand, and a row for the course counts. */
const GROUND = { minX: -6.2, maxX: 6.2, minY: -13.6, maxY: 16 };
/** Where the three course arrows point, in the hitter frame; the counts sit above, behind the far baseline. */
const COURSE_TARGET: Record<Lateral, FramePoint> = { straight: { x: 3.4, y: 8.4 }, center: { x: 0, y: 9 }, cross: { x: -3.4, y: 8.4 } };
const COUNT_Y = 14.4;
const NEUTRAL = "var(--muted-foreground)";

/** The arrangement of the four players when the player hits, and how the shots went in each. The chosen one stands on the stage. */
export function FormationSection({ page, player, open, focus, setFocus }: SectionProps) {
  const formation = page.byPlayer[player.id].formation;
  const [all, setAll] = useState(false);
  const part = chosenPart(page, player, "formation", focus);
  const chosen = formation?.groups.find(({ key }) => formationKeyText(key) === part) ?? null;
  if (formation === null || chosen === null) {
    return (
      <AnalysisSection id="formation" title="配置と打球" estimated={formation?.estimated ?? false}>
        <EmptyNote>{formation === null ? "この試合には選手の位置の記録がありません。" : `${player.name}の打球で、4人の位置がそろったものはありません。`}</EmptyNote>
      </AnalysisSection>
    );
  }
  // The largest arrangements, and a marked one even when it is not among them.
  const marked = new Set([formation.mostMisses, formation.courseSkew?.key]);
  const main = formation.groups.filter((group, i) => i < FIRST || marked.has(formationKeyText(group.key)) || group === chosen);
  const shown = all ? formation.groups : main;
  const rest = formation.groups.length - main.length;
  const labels = formationLabels(chosen.key);
  const items = chosen.shots.flatMap(({ pointId, shotId }) => (pointId === null ? [] : [{ pointId, shotId }]));
  return (
    <AnalysisSection id="formation" title="配置と打球" estimated={formation.estimated}>
      <ul className="grid gap-2 @xs:grid-cols-2 @2xl:grid-cols-4">
        {shown.map((group) => (
          <li key={formationKeyText(group.key)}>
            <FormationCard group={group} formation={formation} side={player.side} chosen={group === chosen} onChoose={() => setFocus(formationKeyText(group.key))} />
          </li>
        ))}
      </ul>
      {rest > 0 && (
        <Button variant="ghost" className="min-h-11 w-fit text-muted-foreground" aria-expanded={all} onClick={() => setAll(!all)}>
          {all ? "主な配置だけにする" : `ほかの配置（${rest}）`}
        </Button>
      )}
      <PartRow label={`${labels.own}対${labels.opponent}`} detail={`${chosen.shots.length}本`} title={`${player.name}・相手${labels.opponent}（${items.length}本）`} items={items} open={open} />
      <Legend side={player.side} />
    </AnalysisSection>
  );
}

function FormationCard({ group, formation, side, chosen, onChoose }: {
  group: FormationGroup;
  formation: FormationAnalysis;
  side: PlayerCard["side"];
  chosen: boolean;
  onChoose: () => void;
}) {
  const key = formationKeyText(group.key);
  const labels = formationLabels(group.key);
  const miss = shareText(group.miss, "本");
  const mostMisses = formation.mostMisses === key;
  const skew = formation.courseSkew?.key === key ? formation.courseSkew.course : null;
  const courses = LATERALS.map((lateral) => `${COURSE_LABEL[lateral]}${group.courses[lateral]}本`).join("・");
  return (
    <button
      type="button"
      data-formation={key}
      aria-pressed={chosen}
      className={cn(SURFACE, PART, "flex h-full w-full gap-3 p-3 text-left", chosen && CHOSEN)}
      aria-label={`自分たち ${labels.own}、相手 ${labels.opponent}: ${group.shots.length}本、ミス${miss?.text ?? "は結果不明"}、${courses}`}
      onClick={onChoose}
    >
      <MiniCourt group={group} side={side} />
      <span className="flex min-w-0 flex-1 flex-col">
        <span className="text-[13px] leading-snug font-semibold">{labels.own}<span className="font-normal text-muted-foreground"> 対 </span>{labels.opponent}</span>
        <span className="mt-0.5 text-[11px] text-muted-foreground">{group.shots.length}本</span>
        {(mostMisses || skew) && (
          <span className="mt-1.5 w-fit rounded-md bg-white/9 px-1.5 py-0.5 text-[10px] leading-snug">
            {mostMisses ? "ミスが多い" : `${COURSE_LABEL[skew!]}が多い`}
          </span>
        )}
        <span className="mt-auto pt-2">
          <span className="block text-[11px] text-muted-foreground">ミス</span>
          {miss ? <span className={cn("font-numeric leading-tight font-bold", miss.kind === "percent" ? "text-xl" : "text-[13px]")}>{miss.text}</span> : <span className="text-xs">結果不明</span>}
        </span>
      </span>
    </button>
  );
}

/** The court in the hitter frame: the hitter's end at the bottom, the hitter on the right. */
function MiniCourt({ group, side }: { group: FormationGroup; side: PlayerCard["side"] }) {
  const own = side ? SIDE_COLOR[side] : NEUTRAL;
  const opponent = side ? SIDE_COLOR[side === "A" ? "B" : "A"] : NEUTRAL;
  const { hitter, partner, opponents } = group.median;
  return (
    <span className="w-13 shrink-0" aria-hidden>
      <CourtSvg title="" ground={GROUND} className="rounded-md">
        {LATERALS.map((lateral) => {
          const count = group.courses[lateral];
          const target = COURSE_TARGET[lateral];
          const share = group.landed === 0 ? 0 : count / group.landed;
          return (
            <g key={lateral} opacity={count === 0 ? 0.25 : 0.85}>
              <line
                x1={hitter.x} y1={hitter.y} x2={target.x} y2={target.y}
                stroke="var(--foreground)" strokeWidth={0.12 + share * 0.9} strokeLinecap="round"
                strokeDasharray={count === 0 ? "0.4 0.5" : undefined}
              />
              <text x={target.x} y={-COUNT_Y} transform="scale(1,-1)" textAnchor="middle" dominantBaseline="middle" fontSize={2.2} fontWeight={600} fill="white">
                {count}
              </text>
            </g>
          );
        })}
        {opponents.map((spot, i) => (
          <rect key={i} x={spot.x - 0.7} y={spot.y - 0.7} width={1.4} height={1.4} rx={0.2} fill={opponent} stroke="white" strokeWidth={0.18} />
        ))}
        <circle cx={partner.x} cy={partner.y} r={0.75} fill={own} stroke="white" strokeWidth={0.18} />
        <circle cx={hitter.x} cy={hitter.y} r={1.05} fill={own} stroke="var(--foreground)" strokeWidth={0.32} />
      </CourtSvg>
    </span>
  );
}

function Legend({ side }: { side: PlayerCard["side"] }) {
  const own = side ? SIDE_COLOR[side] : NEUTRAL;
  const opponent = side ? SIDE_COLOR[side === "A" ? "B" : "A"] : NEUTRAL;
  return (
    <ul className="flex flex-wrap gap-x-3 gap-y-1 px-1 text-[11px] text-muted-foreground" aria-label="図の見方">
      <li className="flex items-center gap-1.5">
        <span className="size-3 rounded-full border-2 border-foreground" style={{ background: own }} aria-hidden />打った人
      </li>
      <li className="flex items-center gap-1.5"><span className="size-2.5 rounded-full" style={{ background: own }} aria-hidden />パートナー</li>
      <li className="flex items-center gap-1.5"><span className="size-2.5 rounded-[2px]" style={{ background: opponent }} aria-hidden />相手</li>
      <li className="flex items-center gap-1.5"><span className="h-1 w-4 rounded-full bg-foreground/80" aria-hidden />打ったコース（左からクロス・センター・ストレート）</li>
    </ul>
  );
}
