"use client";

import type { ReactNode } from "react";

import { type Importance, IMPORTANCE_LABEL, IMPORTANCES, RALLY_BUCKETS } from "@/lib/analysis/pressure";
import { chosenPart } from "@/lib/analysis/section-parts";
import { type Share, shareText } from "@/lib/analysis/small-sample";
import { SIDE_COLOR } from "@/lib/format";
import { cn } from "@/lib/utils";

import type { SectionProps } from "./match-analysis";
import { AnalysisSection, CHOSEN, PART, PartRow, SURFACE } from "./section";

/** Own errors on important points against the rest, and the pair's results by rally length. */
export function PressureSection({ page, player, open, focus, setFocus }: SectionProps) {
  const { ownErrors, rally, estimated } = page.byPlayer[player.id].pressure;
  const part = chosenPart(page, player, "pressure", focus);
  const chosen = IMPORTANCES.find((id) => id === part) ?? null;
  const shown: readonly Importance[] = chosen ? [chosen] : IMPORTANCES;
  const items = shown.flatMap((id) => ownErrors[id].pointIds).map((pointId) => ({ pointId, shotId: null }));
  return (
    <AnalysisSection id="pressure" title="重要ポイント・ラリーの長さ" estimated={estimated}>
      <article className={cn(SURFACE, "flex flex-col gap-2 p-4")} aria-labelledby="pressure-important">
        <div>
          <h3 id="pressure-important" className="text-sm font-semibold">自分のミスで終わった割合</h3>
          <p className="mt-0.5 text-[11px] text-muted-foreground">重要ポイントは、どちらかがゲームを取れるポイントとデュース</p>
        </div>
        <div className="-mx-2 flex flex-col">
          {IMPORTANCES.map((id) => (
            <ShareBar key={id} id={`pressure-${id}`} label={IMPORTANCE_LABEL[id]} share={ownErrors[id]} unit="点" fill="var(--shot-miss)"
              chosen={id === chosen} onChoose={ownErrors[id].m === 0 ? null : () => setFocus(id === chosen ? null : id)} />
          ))}
        </div>
      </article>
      {items.length > 0 && (
        <PartRow label={chosen ? `${IMPORTANCE_LABEL[chosen]}でのミス` : "自分のミス"} detail={`${items.length}点`}
          title={`${player.name}のミス${chosen ? `・${IMPORTANCE_LABEL[chosen]}` : ""}（${items.length}点）`} items={items} open={open} />
      )}
      <article className={cn(SURFACE, "flex flex-col gap-2 p-4")} aria-labelledby="pressure-rally">
        <div>
          <h3 id="pressure-rally" className="text-sm font-semibold">ラリーの長さとペアの得点率</h3>
          <p className="mt-0.5 text-[11px] text-muted-foreground">サーブから数えた打球数（ダブルフォルトは0球）</p>
        </div>
        <div className="-mx-2 flex flex-col">
          {RALLY_BUCKETS.map(({ id, label }) => {
            const bucket = rally[id];
            return (
              <ShareBar key={id} id={`rally-${id}`} label={label} share={bucket.won} unit="点" chosen={false}
                fill={player.side ? SIDE_COLOR[player.side] : "var(--muted-foreground)"}
                onChoose={bucket.pointIds.length === 0 ? null : () => open({
                  kind: "list", list: { title: `${label}のラリー（${bucket.pointIds.length}点）`, items: bucket.pointIds.map((pointId) => ({ pointId, shotId: null })) },
                })}
                note={bucket.ownErrors.length > 0 ? `自分のミス${bucket.ownErrors.length}点` : null}
              />
            );
          })}
        </div>
      </article>
    </AnalysisSection>
  );
}

/** One labelled share on a row: a bar from ten items on, the count alone below that. */
function ShareBar({ id, label, share, unit, fill, note = null, chosen, onChoose }: {
  id: string; label: string; share: Share; unit: "本" | "点"; fill: string; note?: ReactNode; chosen: boolean; onChoose: (() => void) | null;
}) {
  const text = shareText(share, unit);
  const value = text?.kind === "percent" ? text.value : null;
  const body = (
    <>
      <span className="text-[13px]">{label}</span>
      <span className="flex min-w-0 flex-col gap-1">
        <span className="block h-2 w-full overflow-hidden rounded-full bg-white/6" aria-hidden>
          {value !== null && <span className="block h-full rounded-full" style={{ width: `${Math.max(value * 100, 1)}%`, background: fill }} />}
        </span>
        {(value !== null || note) && (
          <span className="text-[11px] text-muted-foreground">{[value !== null ? `${share.n}${unit}中${share.m}${unit}` : null, note].filter(Boolean).join("・")}</span>
        )}
      </span>
      <span className={cn("font-numeric text-right font-semibold", value !== null ? "text-base" : "text-[13px]")}>{text?.text ?? "記録なし"}</span>
    </>
  );
  const grid = "grid min-h-12 w-full grid-cols-[5.25rem_minmax(0,1fr)_4.25rem] items-center gap-3 rounded-xl px-2 py-1.5 text-left";
  return onChoose === null ? (
    <div className={grid} data-share={id}>{body}</div>
  ) : (
    <button type="button" data-share={id} aria-pressed={chosen} onClick={onChoose} className={cn(grid, PART, chosen && CHOSEN)}>{body}</button>
  );
}
