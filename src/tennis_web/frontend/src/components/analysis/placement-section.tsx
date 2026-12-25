"use client";

import { DEPTH_ZONES } from "@/lib/analysis/placement";
import { chosenPart } from "@/lib/analysis/section-parts";
import { shareText } from "@/lib/analysis/small-sample";
import { DEPTH_LABEL, depthZone } from "@/lib/court/geometry";
import { cn } from "@/lib/utils";

import type { SectionProps } from "./match-analysis";
import { AnalysisSection, CHOSEN, EmptyNote, PART, PartRow, SURFACE } from "./section";

const DEPTH_FILL = { short: "var(--depth-1)", middle: "var(--depth-2)", deep: "var(--depth-3)" } as const;

/** How deep the player's shots that went in landed. The landings and paths are on the stage. */
export function PlacementSection({ page, player, open, focus, setFocus }: SectionProps) {
  const { marks, depth, inCount, unplaced, estimated } = page.byPlayer[player.id].placement;
  const outs = marks.filter((mark) => mark.call === "out").length;
  const part = chosenPart(page, player, "placement", focus);
  const chosen = DEPTH_ZONES.find((zone) => zone === part) ?? null;
  const items = marks.flatMap(({ pointId, shotId, y, call }) => (
    pointId === null || (chosen !== null && (call !== "in" || depthZone(Math.abs(y)) !== chosen)) ? [] : [{ pointId, shotId }]));
  return (
    <AnalysisSection id="placement" title="配球" estimated={estimated}>
      {marks.length === 0 ? (
        <EmptyNote>{player.name}の打球で着地点がわかったものはありません。</EmptyNote>
      ) : (
        <>
          {inCount > 0 && (
            <div className={cn(SURFACE, "flex flex-col gap-3 p-4")} data-testid="depth-share">
              <h3 className="text-sm font-semibold">入った打球の深さ</h3>
              <div className="flex h-3 w-full gap-0.5 overflow-hidden rounded-full" aria-hidden>
                {DEPTH_ZONES.filter((zone) => depth[zone] > 0).map((zone) => (
                  <span key={zone} style={{ flexGrow: depth[zone], flexBasis: 0, background: DEPTH_FILL[zone] }} />
                ))}
              </div>
              <ul className="-mx-2 grid grid-cols-[repeat(3,auto)]">
                {DEPTH_ZONES.map((zone) => {
                  const text = shareText({ n: inCount, m: depth[zone] }, "本");
                  return (
                    <li key={zone}>
                      <button type="button" aria-pressed={zone === chosen} disabled={depth[zone] === 0} onClick={() => setFocus(zone === chosen ? null : zone)} data-depth={zone}
                        className={cn(PART, "flex w-full flex-col gap-1 rounded-xl p-2 text-left", zone === chosen && CHOSEN)}>
                        <span className="flex items-center gap-1.5 text-[11px] whitespace-nowrap text-muted-foreground">
                          <span aria-hidden className="size-2.5 shrink-0 rounded-sm" style={{ background: DEPTH_FILL[zone] }} />
                          {DEPTH_LABEL[zone]}
                        </span>
                        <span className={cn("font-numeric leading-none font-bold", text?.kind === "percent" ? "text-2xl" : "text-base")}>{text?.text}</span>
                        <span className="font-numeric text-[11px] text-muted-foreground">{depth[zone]}本</span>
                      </button>
                    </li>
                  );
                })}
              </ul>
            </div>
          )}
          <PartRow
            label={chosen ? DEPTH_LABEL[chosen] : "着地点がわかった打球"}
            detail={chosen ? `${depth[chosen]}本` : `${marks.length}本${outs > 0 ? `（アウト${outs}本）` : ""}`}
            title={`${player.name}の打球${chosen ? `・${DEPTH_LABEL[chosen]}` : ""}（${items.length}本）`} items={items} open={open}
          />
          {unplaced > 0 && <p className="px-1 text-xs text-muted-foreground">向きが不明な{unplaced}本は3Dにありません</p>}
        </>
      )}
    </AnalysisSection>
  );
}
