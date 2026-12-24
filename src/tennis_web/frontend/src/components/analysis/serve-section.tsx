"use client";

import { Button } from "@/components/ui/button";
import type { AnalysisPage } from "@/lib/analysis/page-model";
import type { PlayerCard } from "@/lib/analysis/players";
import { SERVE_SIDE_LABEL } from "@/lib/analysis/serves";
import { shareText, type Share } from "@/lib/analysis/small-sample";
import { SERVE_SIDES } from "@/lib/contract/serve-analysis";
import { SIDE_COLOR } from "@/lib/format";
import type { OpenDrawer } from "./drawer-state";
import { LandingPlot } from "./landing-plot";
import { AnalysisSection } from "./section";

const SECOND_SERVE_COLOR = "#4b5563";
/** A serve whose number is unknown is neither a 1st nor a 2nd serve. */
const UNKNOWN_SERVE_COLOR = "#d1d5db";

function Figure({ label, share, unit }: { label: string; share: Share; unit: "本" | "点" }) {
  const text = shareText(share, unit);
  if (text === null) return null;
  return (
    <div className="flex flex-col">
      <dt className="text-xs text-muted-foreground">{label}</dt>
      <dd className="flex items-baseline gap-1.5">
        <span className={text.kind === "percent" ? "font-numeric text-2xl font-semibold" : "text-base font-semibold"}>{text.text}</span>
        {text.kind === "percent" && <span className="text-[11px] text-muted-foreground">{share.n}{unit}中{share.m}{unit}</span>}
      </dd>
    </div>
  );
}

/** Deuce and ad court: first serves in and points won, with where the serves landed. */
export function ServeSection({ page, player, open }: { page: AnalysisPage; player: PlayerCard; open: OpenDrawer }) {
  const serve = page.byPlayer[player.id].serve;
  const color = player.side ? SIDE_COLOR[player.side] : "var(--muted-foreground)";
  const sides = SERVE_SIDES.filter((side) => serve.sides[side].firstIn.n > 0 || serve.sides[side].won.n > 0);
  const landingColor = { 1: color, 2: SECOND_SERVE_COLOR, unknown: UNKNOWN_SERVE_COLOR };
  const linked = serve.landings.filter((landing) => landing.pointId !== null);
  return (
    <AnalysisSection id="serve" title="サーブ" estimated={serve.estimated}>
      {serve.attempts === 0 ? (
        <p className="rounded-2xl border border-dashed bg-card p-4 text-sm text-muted-foreground">この試合で{player.name}のサーブの記録はありません。</p>
      ) : (
        // Two short side rows and the video button beside a compact plot, so neither column leaves a gap.
        <div className="grid gap-3 md:grid-cols-[minmax(0,1fr)_13rem] md:items-start">
          <div className="flex flex-col gap-3">
            {sides.map((side) => (
              <article key={side} className="flex flex-wrap items-center justify-between gap-x-6 gap-y-2 rounded-2xl border bg-card px-4 py-3" aria-labelledby={`serve-${side}`}>
                <h3 id={`serve-${side}`} className="text-sm font-semibold">{SERVE_SIDE_LABEL[side]}サイド</h3>
                <dl className="grid grid-cols-2 gap-6 sm:min-w-72">
                  <Figure label="1stサーブ" share={serve.sides[side].firstIn} unit="本" />
                  <Figure label="得点" share={serve.sides[side].won} unit="点" />
                </dl>
              </article>
            ))}
            {(serve.unknownSide.firstIn.n > 0 || serve.unknownSide.won.n > 0) && (
              <p className="text-xs text-muted-foreground">
                サイド不明: 1stサーブ{serve.unknownSide.firstIn.n}本・{serve.unknownSide.won.n}点（キー数値には含む）
              </p>
            )}
            {linked.length > 0 && (
              <Button variant="outline" className="min-h-11 w-fit" onClick={() => open({
                kind: "list",
                list: { title: `${player.name}のサーブ（${linked.length}本）`, items: linked.map(({ pointId, shotId }) => ({ pointId: pointId!, shotId })) },
              })}>
                サーブを映像で見る（{linked.length}本）
              </Button>
            )}
          </div>
          {serve.landings.length > 0 && (
            <div className="flex flex-col gap-2">
              <LandingPlot
                title={`${player.name}のサーブの着地点`}
                dots={serve.landings.map((landing, i) => ({
                  key: `${landing.shotId ?? i}`,
                  x: landing.x,
                  y: landing.y,
                  call: landing.result === "in" ? "in" : "out",
                  color: landingColor[landing.serveNumber ?? "unknown"],
                  onSelect: landing.pointId === null ? null : () => open({ kind: "point", pointId: landing.pointId!, shotId: landing.shotId }),
                }))}
              />
              <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-[11px] text-muted-foreground">
                <span className="flex items-center gap-1"><span className="size-2.5 rounded-full" style={{ background: color }} />1st</span>
                <span className="flex items-center gap-1"><span className="size-2.5 rounded-full" style={{ background: SECOND_SERVE_COLOR }} />2nd</span>
                {serve.landings.some((landing) => landing.serveNumber === null) && (
                  <span className="flex items-center gap-1"><span className="size-2.5 rounded-full ring-1 ring-foreground/30" style={{ background: UNKNOWN_SERVE_COLOR }} />1st・2nd不明</span>
                )}
                <span className="flex items-center gap-1"><span aria-hidden className="font-bold text-status-critical">×</span>フォルト</span>
              </div>
            </div>
          )}
        </div>
      )}
    </AnalysisSection>
  );
}
