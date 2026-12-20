"use client";

import { Button } from "@/components/ui/button";
import type { AnalysisPage } from "@/lib/analysis/page-model";
import { DEPTH_ZONES } from "@/lib/analysis/placement";
import type { PlayerCard } from "@/lib/analysis/players";
import { shareText } from "@/lib/analysis/small-sample";
import { DEPTH_LABEL } from "@/lib/court/geometry";
import { SIDE_COLOR } from "@/lib/format";
import type { OpenDrawer } from "./drawer-state";
import { LandingPlot } from "./landing-plot";
import { AnalysisSection } from "./section";

const DEPTH_FILL = { short: "var(--depth-1)", middle: "var(--depth-2)", deep: "var(--depth-3)" } as const;

/** Where the player's shots landed, and how deep the ones that went in were. */
export function PlacementSection({ page, player, open }: { page: AnalysisPage; player: PlayerCard; open: OpenDrawer }) {
  const { marks, depth, inCount, unplaced, estimated } = page.byPlayer[player.id].placement;
  const color = player.side ? SIDE_COLOR[player.side] : "var(--muted-foreground)";
  const linked = marks.filter((mark) => mark.pointId !== null);
  const outs = marks.filter((mark) => mark.call === "out").length;
  return (
    <AnalysisSection id="placement" title="配球" estimated={estimated}>
      {marks.length === 0 ? (
        <p className="rounded-2xl border border-dashed bg-card p-4 text-sm text-muted-foreground">{player.name}の打球で着地点がわかったものはありません。</p>
      ) : (
        <div className="grid gap-3 md:grid-cols-[minmax(0,18rem)_minmax(0,1fr)]">
          <LandingPlot
            title={`${player.name}の打球の着地点（サーブを除く）`}
            dots={marks.map((mark) => ({
              key: mark.shotId, x: mark.x, y: mark.y, call: mark.call, color,
              onSelect: mark.pointId === null ? null : () => open({ kind: "point", pointId: mark.pointId!, shotId: mark.shotId }),
            }))}
          />
          <div className="flex flex-col gap-3">
            <DepthShare depth={depth} inCount={inCount} />
            <p className="text-xs text-muted-foreground">
              着地点がわかった{marks.length}本{outs > 0 ? `（アウト${outs}本は×）` : ""}{unplaced > 0 ? `。向きが不明な${unplaced}本は図にありません` : ""}
            </p>
            {linked.length > 0 && (
              <Button variant="outline" className="min-h-11 w-fit" onClick={() => open({
                kind: "list",
                list: { title: `${player.name}の打球（${linked.length}本）`, items: linked.map(({ pointId, shotId }) => ({ pointId: pointId!, shotId })) },
              })}>
                打球を映像で見る（{linked.length}本）
              </Button>
            )}
          </div>
        </div>
      )}
    </AnalysisSection>
  );
}

/** Three-way depth share of the landings called in: a stacked bar with each part labelled. */
function DepthShare({ depth, inCount }: { depth: Record<(typeof DEPTH_ZONES)[number], number>; inCount: number }) {
  if (inCount === 0) return null;
  return (
    <div className="flex flex-col gap-2 rounded-2xl border bg-card p-4" data-testid="depth-share">
      <h3 className="text-sm font-semibold">入った打球の深さ</h3>
      <div className="flex h-8 w-full gap-0.5 overflow-hidden rounded-lg" aria-hidden>
        {DEPTH_ZONES.filter((zone) => depth[zone] > 0).map((zone) => (
          <span key={zone} style={{ flexGrow: depth[zone], flexBasis: 0, background: DEPTH_FILL[zone] }} />
        ))}
      </div>
      <dl className="grid grid-cols-3 gap-2 text-center">
        {DEPTH_ZONES.map((zone) => {
          const text = shareText({ n: inCount, m: depth[zone] }, "本");
          return (
            <div key={zone} className="flex flex-col">
              <dt className="flex items-center justify-center gap-1 text-[11px] text-muted-foreground">
                <span aria-hidden className="size-2.5 rounded-sm" style={{ background: DEPTH_FILL[zone] }} />
                {DEPTH_LABEL[zone]}
              </dt>
              <dd className="font-numeric text-base font-semibold">{text?.text}</dd>
            </div>
          );
        })}
      </dl>
    </div>
  );
}
