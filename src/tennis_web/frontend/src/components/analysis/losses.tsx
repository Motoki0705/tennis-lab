"use client";

import { OWN_ERROR_FILL as KIND_FILL, OWN_ERROR_LABEL as KIND_LABEL } from "@/lib/analysis/point-finish";
import { chosenPart } from "@/lib/analysis/section-parts";
import { cn } from "@/lib/utils";

import type { SectionProps } from "./match-analysis";
import { AnalysisSection, CHOSEN, EmptyNote, PART, PartRow, SURFACE } from "./section";

/** Said when no known ending is the player's own miss; what is not known is named beside it. */
function noOwnError(name: string, lost: number | null, unknown: number): string {
  const known = unknown > 0 ? "終わり方がわかった" : "";
  const among = lost ? `${known}ペアの失点${lost}点` : known ? `${known}ポイント` : "この試合";
  return `${among}に、${name}のミスで終わったものはありません。${unknown > 0 ? `終わり方がわからないポイントが${unknown}点あります。` : ""}`;
}

/** How much of the pair's lost points the player's own errors are, and the errors by kind. */
export function Losses({ page, player, open, focus, setFocus }: SectionProps) {
  const { kinds, lostPointIds, unattributed, estimated } = page.byPlayer[player.id].losses;
  const lost = lostPointIds?.length ?? null;
  const total = kinds.reduce((sum, { pointIds }) => sum + pointIds.length, 0);
  const most = Math.max(1, ...kinds.map(({ pointIds }) => pointIds.length));
  const part = chosenPart(page, player, "losses", focus);
  const chosen = kinds.find(({ kind }) => kind === part) ?? null;
  return (
    <AnalysisSection id="losses" title="どう失点したか" estimated={estimated}>
      {total === 0 ? (
        <EmptyNote>{noOwnError(player.name, lost, unattributed.all)}</EmptyNote>
      ) : (
        <>
          <div className={cn(SURFACE, "flex flex-col gap-3 p-4")}>
            {lost !== null && (
              <div className="flex flex-col gap-2">
                <p className="flex items-baseline gap-1.5 text-[13px] text-muted-foreground">
                  {unattributed.all > 0 ? "終わり方がわかった" : ""}ペアの失点
                  <span className="font-numeric text-base font-semibold text-foreground">{lost}</span>点のうち、自分のミス
                  <span className="font-numeric text-2xl leading-none font-bold text-foreground">{total}</span>点
                </p>
                <div className="flex h-3 w-full gap-0.5 overflow-hidden rounded-full bg-white/8" aria-hidden>
                  {kinds.map(({ kind, pointIds }) => <span key={kind} style={{ width: `${(pointIds.length / Math.max(lost, total)) * 100}%`, background: KIND_FILL[kind] }} />)}
                </div>
              </div>
            )}
            <ul className="-mx-2 flex flex-col" aria-label={`${player.name}のミスの内訳`}>
              {kinds.map(({ kind, pointIds }) => (
                <li key={kind}>
                  <button type="button" aria-pressed={kind === chosen?.kind} onClick={() => setFocus(kind === chosen?.kind ? null : kind)} data-loss={kind}
                    className={cn(PART, "grid min-h-11 w-full grid-cols-[7rem_minmax(0,1fr)_2rem] items-center gap-3 rounded-xl px-2 text-left", kind === chosen?.kind && CHOSEN)}>
                    <span className="text-[13px]">{KIND_LABEL[kind]}</span>
                    <span className="h-2.5 rounded-r-sm" style={{ width: `${(pointIds.length / most) * 100}%`, background: KIND_FILL[kind] }} aria-hidden />
                    <span className="font-numeric text-right text-base font-semibold">{pointIds.length}<span className="sr-only">点</span></span>
                  </button>
                </li>
              ))}
            </ul>
          </div>
          <PartRow
            label={chosen ? KIND_LABEL[chosen.kind] : "自分のミスすべて"} detail={`${chosen ? chosen.pointIds.length : total}点`}
            title={`${player.name}の${chosen ? KIND_LABEL[chosen.kind] : "ミス"}`}
            items={(chosen ? [chosen] : kinds).flatMap(({ pointIds }) => pointIds.map((pointId) => ({ pointId, shotId: null })))} open={open}
          />
        </>
      )}
    </AnalysisSection>
  );
}
