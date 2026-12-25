"use client";

import { chosenPart } from "@/lib/analysis/section-parts";
import { SERVE_SIDE_LABEL } from "@/lib/analysis/serves";
import { type Share, shareText } from "@/lib/analysis/small-sample";
import { SERVE_SIDES } from "@/lib/contract/serve-analysis";
import { servesOf } from "@/lib/stage/section-scenes";
import { cn } from "@/lib/utils";

import type { SectionProps } from "./match-analysis";
import { AnalysisSection, CHOSEN, EmptyNote, PART, PartRow, SURFACE } from "./section";

function Figure({ label, share, unit }: { label: string; share: Share; unit: "本" | "点" }) {
  const text = shareText(share, unit);
  return (
    <span className="flex flex-col gap-1">
      <span className="text-[11px] text-muted-foreground">{label}</span>
      {text === null ? <span className="text-[13px] text-muted-foreground">記録なし</span> : (
        <>
          <span className={cn("font-numeric leading-none font-bold", text.kind === "percent" ? "text-3xl" : "text-lg")}>{text.text}</span>
          {text.kind === "percent" && <span className="font-numeric text-[11px] text-muted-foreground">{share.n}{unit}中{share.m}{unit}</span>}
        </>
      )}
    </span>
  );
}

/** Deuce and ad court: first serves in and points won. The serves themselves are on the stage. */
export function ServeSection({ page, player, open, focus, setFocus }: SectionProps) {
  const serve = page.byPlayer[player.id].serve;
  const sides = SERVE_SIDES.filter((side) => serve.sides[side].firstIn.n > 0 || serve.sides[side].won.n > 0);
  const part = chosenPart(page, player, "serve", focus);
  const chosen = sides.find((side) => side === part) ?? null;
  const items = servesOf(page, player.id, chosen).map(({ shot, point }) => ({ pointId: point.id, shotId: shot.id }));
  const count = chosen ? serve.hits[chosen] : serve.hits.deuce + serve.hits.ad + serve.hits.unknown;
  return (
    <AnalysisSection id="serve" title="サーブ" estimated={serve.estimated}>
      {serve.attempts === 0 ? (
        <EmptyNote>この試合で{player.name}のサーブの記録はありません。</EmptyNote>
      ) : (
        <>
          <ul className="grid grid-cols-2 gap-2">
            {sides.map((side) => (
              <li key={side}>
                <button type="button" aria-pressed={side === chosen} onClick={() => setFocus(side === chosen ? null : side)} data-serve-side={side}
                  className={cn(SURFACE, PART, "flex h-full w-full flex-col gap-4 p-4 text-left", side === chosen && CHOSEN)}>
                  <span className="text-sm font-semibold">{SERVE_SIDE_LABEL[side]}サイド</span>
                  <span className="grid gap-4 @sm:grid-cols-2">
                    <Figure label="1stの確率" share={serve.sides[side].firstIn} unit="本" />
                    <Figure label="得点率" share={serve.sides[side].won} unit="点" />
                  </span>
                </button>
              </li>
            ))}
          </ul>
          {(serve.unknownSide.firstIn.n > 0 || serve.unknownSide.won.n > 0) && (
            <p className="px-1 text-xs text-muted-foreground">
              サイド不明: 1stサーブ{serve.unknownSide.firstIn.n}本・{serve.unknownSide.won.n}点（キー数値には含む）
            </p>
          )}
          <PartRow label={chosen ? `${SERVE_SIDE_LABEL[chosen]}サイドのサーブ` : "すべてのサーブ"} detail={`${count}本`} title={`${player.name}のサーブ（${items.length}本）`} items={items} open={open} />
        </>
      )}
    </AnalysisSection>
  );
}
