"use client";

import type { AnalysisPage } from "@/lib/analysis/page-model";
import type { PlayerCard } from "@/lib/analysis/players";
import type { OwnErrorKind } from "@/lib/analysis/point-finish";
import type { OpenDrawer } from "./drawer-state";
import { AnalysisSection } from "./section";

export const LOSS_KIND_LABEL: Record<OwnErrorKind, string> = {
  net_error: "ネット",
  out_long: "ロング",
  out_wide: "サイド",
  out_both: "ロング＋サイド",
  double_fault: "ダブルフォルト",
};

/** Categorical fills in a fixed order; the legend beside the bar names each kind with its count. */
const KIND_FILL: Record<OwnErrorKind, string> = {
  net_error: "var(--loss-1)",
  out_long: "var(--loss-2)",
  out_wide: "var(--loss-3)",
  out_both: "var(--loss-4)",
  double_fault: "var(--loss-5)",
};

/** The player's own errors by kind, as one bar; a part opens those points. */
export function Losses({ page, player, open }: { page: AnalysisPage; player: PlayerCard; open: OpenDrawer }) {
  const { kinds, lost, estimated } = page.byPlayer[player.id].losses;
  const total = kinds.reduce((sum, kind) => sum + kind.pointIds.length, 0);
  return (
    <AnalysisSection id="losses" title="どう失点したか" estimated={estimated}
      aside={lost === null ? undefined : `ペアの失点 ${lost}点のうち自分のミス ${total}点`}>
      {total === 0 ? (
        <p className="rounded-2xl border border-dashed bg-card p-4 text-sm text-muted-foreground">この試合で{player.name}のミスで終わったポイントはありません。</p>
      ) : (
        <div className="flex flex-col gap-2 rounded-2xl border bg-card p-4">
          <div className="flex h-10 w-full gap-0.5 overflow-hidden rounded-lg" role="group" aria-label={`${player.name}のミスの内訳`}>
            {kinds.map(({ kind, pointIds }) => (
              <button
                key={kind}
                type="button"
                aria-label={`${LOSS_KIND_LABEL[kind]} ${pointIds.length}点。映像を見る`}
                onClick={() => open({ kind: "list", list: { title: `${player.name}の${LOSS_KIND_LABEL[kind]}`, items: pointIds.map((pointId) => ({ pointId, shotId: null })) } })}
                className="min-w-10 outline-none transition-opacity hover:opacity-85 focus-visible:ring-3 focus-visible:ring-ring/60 focus-visible:ring-inset motion-reduce:transition-none"
                style={{ flexGrow: pointIds.length, flexBasis: 0, background: KIND_FILL[kind] }}
              />
            ))}
          </div>
          <ul className="flex flex-wrap gap-x-4 gap-y-1 text-sm">
            {kinds.map(({ kind, pointIds }) => (
              <li key={kind} className="flex items-center gap-1.5">
                <span aria-hidden className="size-3 rounded-sm" style={{ background: KIND_FILL[kind] }} />
                {LOSS_KIND_LABEL[kind]}
                <span className="font-numeric font-semibold">{pointIds.length}</span>
              </li>
            ))}
          </ul>
        </div>
      )}
    </AnalysisSection>
  );
}
