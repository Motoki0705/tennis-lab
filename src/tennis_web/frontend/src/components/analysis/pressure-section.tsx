"use client";

import type { AnalysisPage } from "@/lib/analysis/page-model";
import type { PlayerCard } from "@/lib/analysis/players";
import { RALLY_BUCKETS, type Importance } from "@/lib/analysis/pressure";
import { shareText, type Share } from "@/lib/analysis/small-sample";
import { SIDE_COLOR } from "@/lib/format";
import type { OpenDrawer } from "./drawer-state";
import { AnalysisSection } from "./section";

const IMPORTANCE_LABEL: Record<Importance, string> = { important: "重要ポイント", normal: "それ以外" };
const MISS_FILL = "var(--miss-high)";

/** Own errors on important points against the rest, and the pair's results by rally length. */
export function PressureSection({ page, player, open }: { page: AnalysisPage; player: PlayerCard; open: OpenDrawer }) {
  const { ownErrors, rally, estimated } = page.byPlayer[player.id].pressure;
  const pairColor = player.side ? SIDE_COLOR[player.side] : "var(--muted-foreground)";
  return (
    <AnalysisSection id="pressure" title="重要ポイント・ラリーの長さ" estimated={estimated}>
      <div className="grid gap-3 md:grid-cols-2 md:items-start">
        <article className="flex flex-col gap-3 rounded-2xl border bg-card p-4" aria-labelledby="pressure-important">
          <div>
            <h3 id="pressure-important" className="text-sm font-semibold">自分のミスで終わったポイント</h3>
            <p className="mt-0.5 text-[11px] text-muted-foreground">重要ポイント＝どちらかがゲームを取れるポイントとデュース</p>
          </div>
          {(["important", "normal"] as const).map((importance) => {
            const share = ownErrors[importance];
            return (
              <ShareBar
                key={importance}
                id={`pressure-${importance}`}
                label={IMPORTANCE_LABEL[importance]}
                share={share}
                unit="点"
                fill={MISS_FILL}
                extra={share.pointIds.length > 0 && <span className="underline underline-offset-2">映像で見る</span>}
                onOpen={share.pointIds.length === 0 ? null : () => open({
                  kind: "list",
                  list: { title: `${player.name}のミス・${IMPORTANCE_LABEL[importance]}（${share.pointIds.length}点）`, items: share.pointIds.map((pointId) => ({ pointId, shotId: null })) },
                })}
              />
            );
          })}
        </article>
        <article className="flex flex-col gap-3 rounded-2xl border bg-card p-4" aria-labelledby="pressure-rally">
          <div>
            <h3 id="pressure-rally" className="text-sm font-semibold">ラリーの長さとペアの得点率</h3>
            <p className="mt-0.5 text-[11px] text-muted-foreground">サーブから数えた打球数（ダブルフォルトは0球）</p>
          </div>
          {RALLY_BUCKETS.map(({ id, label }) => {
            const bucket = rally[id];
            return (
              <ShareBar
                key={id}
                id={`rally-${id}`}
                label={label}
                share={bucket.won}
                unit="点"
                fill={pairColor}
                extra={bucket.ownErrors.length > 0 ? (
                  <button
                    type="button"
                    className="relative rounded underline-offset-2 outline-none after:absolute after:-inset-x-1 after:-inset-y-3 hover:underline focus-visible:ring-3 focus-visible:ring-ring/50"
                    onClick={() => open({
                      kind: "list",
                      list: { title: `${player.name}のミス・${label}（${bucket.ownErrors.length}点）`, items: bucket.ownErrors.map((pointId) => ({ pointId, shotId: null })) },
                    })}
                  >
                    自分のミス <span className="font-numeric font-medium text-foreground">{bucket.ownErrors.length}点</span>
                  </button>
                ) : <span>自分のミス 0点</span>}
                onOpen={null}
              />
            );
          })}
        </article>
      </div>
    </AnalysisSection>
  );
}

/** One labelled share on a row: a bar from ten items on, the count alone below that. */
function ShareBar({ id, label, share, unit, fill, extra, onOpen }: {
  id: string; label: string; share: Share; unit: "本" | "点"; fill: string; extra?: React.ReactNode; onOpen: (() => void) | null;
}) {
  const text = shareText(share, unit);
  const value = text?.kind === "percent" ? text.value : null;
  const body = (
    <>
      <span className="text-xs">{label}</span>
      <span className="block h-2 w-full overflow-hidden rounded-full bg-muted" aria-hidden>
        {value !== null && <span className="block h-full rounded-full" style={{ width: `${Math.max(value * 100, 1)}%`, background: fill }} />}
      </span>
      <span className="text-right font-numeric text-sm font-semibold">{text?.text ?? "記録なし"}</span>
      <span className="col-start-2 col-end-4 flex flex-wrap gap-x-3 text-[11px] text-muted-foreground">
        {text?.kind === "percent" && <span>{share.n}{unit}中{share.m}{unit}</span>}
        {extra}
      </span>
    </>
  );
  const grid = "grid grid-cols-[4.5rem_minmax(0,1fr)_4.5rem] items-center gap-x-3 gap-y-0.5";
  return onOpen === null ? (
    <div className={grid} data-share={id}>{body}</div>
  ) : (
    <button type="button" data-share={id} onClick={onOpen}
      className={`${grid} -mx-2 min-h-11 rounded-lg px-2 py-1 text-left outline-none hover:bg-muted/50 focus-visible:ring-3 focus-visible:ring-ring/50`}>
      {body}
    </button>
  );
}
