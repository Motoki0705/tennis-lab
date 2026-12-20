"use client";

import { useState } from "react";

import { CourtSvg } from "@/components/court/court-svg";
import { Button } from "@/components/ui/button";
import {
  COURSE_LABEL, formationKeyText, formationLabels, LATERALS, type FormationAnalysis, type FormationGroup, type FramePoint, type Lateral,
} from "@/lib/analysis/formation";
import type { AnalysisPage } from "@/lib/analysis/page-model";
import type { PlayerCard } from "@/lib/analysis/players";
import { shareText } from "@/lib/analysis/small-sample";
import { SIDE_COLOR } from "@/lib/format";
import { cn } from "@/lib/utils";
import type { OpenDrawer } from "./drawer-state";
import { AnalysisSection } from "./section";

const FIRST = 4;
/** The mini court: the doubles court, the room behind the baselines where players stand, and a row for the course counts. */
const GROUND = { minX: -6.2, maxX: 6.2, minY: -13.6, maxY: 16 };
/** Where the three course arrows point, in the hitter frame; the counts sit above, behind the far baseline. */
const COURSE_TARGET: Record<Lateral, FramePoint> = { straight: { x: 3.4, y: 8.4 }, center: { x: 0, y: 9 }, cross: { x: -3.4, y: 8.4 } };
const COUNT_Y = 14.4;
const NEUTRAL = "var(--muted-foreground)";

/** The arrangement of the four players when the player hits, and how the shots went in each. */
export function FormationSection({ page, player, open }: { page: AnalysisPage; player: PlayerCard; open: OpenDrawer }) {
  const formation = page.byPlayer[player.id].formation;
  return (
    <AnalysisSection id="formation" title="配置と打球" estimated={formation?.estimated ?? false}>
      {formation === null ? (
        <p className="rounded-2xl border border-dashed bg-card p-4 text-sm text-muted-foreground">この試合には選手の位置の記録がありません。</p>
      ) : formation.groups.length === 0 ? (
        <p className="rounded-2xl border border-dashed bg-card p-4 text-sm text-muted-foreground">{player.name}の打球で、4人の位置がそろったものはありません。</p>
      ) : (
        <FormationCards formation={formation} player={player} open={open} />
      )}
    </AnalysisSection>
  );
}

function FormationCards({ formation, player, open }: { formation: FormationAnalysis; player: PlayerCard; open: OpenDrawer }) {
  const [all, setAll] = useState(false);
  // The largest arrangements, and a marked one even when it is not among them.
  const marked = new Set([formation.mostMisses, formation.courseSkew?.key]);
  const main = formation.groups.filter((group, i) => i < FIRST || marked.has(formationKeyText(group.key)));
  const shown = all ? formation.groups : main;
  const rest = formation.groups.length - main.length;
  const overall = shareText(formation.overallMiss, "本");
  return (
    <div className="flex flex-col gap-3">
      <p className="text-xs leading-relaxed text-muted-foreground">
        {player.name}が打った瞬間の4人の位置（配置ごとの中央値）。打った人のコートを手前、打った人を右側にそろえて描いています。
        {overall && (
          <> {overall.kind === "percent" ? "全体のミス率は" : "全体ではミスが"}<span className="font-numeric font-medium text-foreground">{overall.text}</span>。</>
        )}
      </p>
      <ul className="grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
        {shown.map((group) => (
          <li key={formationKeyText(group.key)}>
            <FormationCard group={group} formation={formation} player={player} open={open} />
          </li>
        ))}
      </ul>
      {rest > 0 && (
        <Button variant="outline" className="min-h-11 w-fit" aria-expanded={all} onClick={() => setAll(!all)}>
          {all ? "主な配置だけにする" : `ほかの配置（${rest}）`}
        </Button>
      )}
      <Legend side={player.side} />
    </div>
  );
}

function FormationCard({ group, formation, player, open }: { group: FormationGroup; formation: FormationAnalysis; player: PlayerCard; open: OpenDrawer }) {
  const key = formationKeyText(group.key);
  const labels = formationLabels(group.key);
  const miss = shareText(group.miss, "本");
  const mostMisses = formation.mostMisses === key;
  const skew = formation.courseSkew?.key === key ? formation.courseSkew.course : null;
  const items = group.shots.flatMap(({ pointId, shotId }) => (pointId === null ? [] : [{ pointId, shotId }]));
  const courses = LATERALS.map((lateral) => `${COURSE_LABEL[lateral]}${group.courses[lateral]}本`).join("・");
  return (
    <button
      type="button"
      data-formation={key}
      disabled={items.length === 0}
      className={cn(
        "flex h-full w-full gap-3 rounded-2xl border bg-card p-3 text-left outline-none transition-colors",
        "hover:bg-muted/50 focus-visible:ring-3 focus-visible:ring-ring/50 disabled:cursor-default",
        mostMisses && "border-[color:var(--miss-high)]/50",
      )}
      aria-label={`相手 ${labels.opponent}、自分たち ${labels.own}: ${group.shots.length}本、ミス${miss?.text ?? "は結果不明"}、${courses}。打球を映像で見る`}
      onClick={() => open({ kind: "list", list: { title: `${player.name}・相手${labels.opponent}（${items.length}本）`, items } })}
    >
      <MiniCourt group={group} side={player.side} />
      <span className="flex min-w-0 flex-1 flex-col gap-1.5">
        <span className="flex flex-wrap gap-1">
          {mostMisses && <Badge tone="miss">ミスが多い配置</Badge>}
          {skew && <Badge tone="course">{COURSE_LABEL[skew]}が多い配置</Badge>}
        </span>
        <span className="text-[11px] text-muted-foreground">相手</span>
        <span className="-mt-1.5 text-sm font-semibold leading-snug">{labels.opponent}</span>
        <span className="text-[11px] text-muted-foreground">自分たち <span className="text-foreground">{labels.own}</span></span>
        <span className="mt-auto flex items-baseline gap-1.5">
          <span className="text-[11px] text-muted-foreground">ミス</span>
          {miss ? <span className="font-numeric text-lg font-semibold">{miss.text}</span> : <span className="text-xs">結果不明</span>}
        </span>
        <span className="text-[11px] text-muted-foreground">
          {group.shots.length}本
          {group.net > 0 && `・ネット${group.net}`}
          {group.unknownCourse > 0 && `・コース不明${group.unknownCourse}`}
        </span>
      </span>
    </button>
  );
}

function Badge({ tone, children }: { tone: "miss" | "course"; children: React.ReactNode }) {
  return (
    <span className={cn(
      "rounded-full px-2 py-0.5 text-[10px] font-medium ring-1 ring-inset",
      tone === "miss" ? "bg-[color:var(--miss-low)] text-[color:var(--miss-high)] ring-[color:var(--miss-high)]/30" : "bg-muted text-foreground ring-border",
    )}>
      {children}
    </span>
  );
}

/** The court in the hitter frame: the hitter's end at the bottom, the hitter on the right. */
function MiniCourt({ group, side }: { group: FormationGroup; side: PlayerCard["side"] }) {
  const own = side ? SIDE_COLOR[side] : NEUTRAL;
  const opponent = side ? SIDE_COLOR[side === "A" ? "B" : "A"] : NEUTRAL;
  const { hitter, partner, opponents } = group.median;
  return (
    <span className="w-16 shrink-0 sm:w-20" aria-hidden>
      <CourtSvg title="" ground={GROUND} className="rounded-lg">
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
    <ul className="flex flex-wrap gap-x-4 gap-y-1 text-[11px] text-muted-foreground" aria-label="図の見方">
      <li className="flex items-center gap-1.5">
        <span className="size-3 rounded-full border-2 border-foreground" style={{ background: own }} aria-hidden />打った人
      </li>
      <li className="flex items-center gap-1.5"><span className="size-2.5 rounded-full" style={{ background: own }} aria-hidden />パートナー</li>
      <li className="flex items-center gap-1.5"><span className="size-2.5 rounded-[2px]" style={{ background: opponent }} aria-hidden />相手</li>
      <li className="flex items-center gap-1.5"><span className="h-1 w-4 rounded-full bg-foreground/80" aria-hidden />打ったコース（左からクロス・センター・ストレート。太いほど多く、数字は本数）</li>
    </ul>
  );
}
