"use client";

import type { AnalysisPage } from "@/lib/analysis/page-model";
import type { PlayerCard } from "@/lib/analysis/players";
import { trimGrid, type GridCell } from "@/lib/analysis/shot-grid";
import { SMALL_SAMPLE, shareText } from "@/lib/analysis/small-sample";
import { ZONE_LABEL } from "@/lib/contract/shot-analysis";
import type { AnalysisStroke, ContactZone } from "@/lib/contract/types";
import { STROKE_LABEL } from "@/lib/format";
import { cn } from "@/lib/utils";
import type { OpenDrawer } from "./drawer-state";
import { AnalysisSection } from "./section";

const STROKE_SHORT: Record<AnalysisStroke, [string, string?]> = {
  forehand: ["フォア"],
  backhand: ["バック"],
  volley_forehand: ["フォア", "ボレー"],
  volley_backhand: ["バック", "ボレー"],
  smash: ["スマッシュ"],
};

const ZONE_SHORT: Record<ContactZone, [string, string?]> = {
  net_front: ["ネット前"],
  service_line: ["サービス", "ライン付近"],
  midcourt: ["中間"],
  baseline: ["ベース", "ライン付近"],
  behind_baseline: ["ベース", "ラインの後ろ"],
};

/** The colour scale tops out here, so ordinary rates still differ. */
const SCALE_MAX = 0.5;

/** Fill of a counted cell: the violet ramp by miss rate. Small cells are not coloured. */
export function missFill(rate: number): { background: string; dark: boolean } {
  const t = Math.min(Math.max(rate / SCALE_MAX, 0), 1);
  return { background: `color-mix(in oklab, var(--miss-low), var(--miss-high) ${Math.round(t * 100)}%)`, dark: t > 0.55 };
}

function Lines({ lines }: { lines: [string, string?] }) {
  return <>{lines[0]}{lines[1] && <><br />{lines[1]}</>}</>;
}

function Cell({ cell, player, open }: { cell: GridCell; player: PlayerCard; open: OpenDrawer }) {
  const text = shareText({ n: cell.n, m: cell.m }, "本");
  if (text === null) return <td className="rounded-md bg-muted/40" />;
  const fill = text.kind === "percent" ? missFill(text.value) : null;
  const name = `${STROKE_LABEL[cell.stroke]}・${ZONE_LABEL[cell.zone]}`;
  const linked = cell.shots.filter((shot) => shot.pointId !== null);
  const outside = cell.shots.length - linked.length;
  return (
    <td className="p-0">
      <button
        type="button"
        aria-label={`${name}: ${cell.n}本中ミス${cell.m}本${text.kind === "percent" ? `（${text.text}）` : ""}。映像を見る`}
        onClick={() => open({
          kind: "list",
          list: {
            title: `${player.name}の${name}（${cell.n}本中ミス${cell.m}本${outside ? `、ポイント外の${outside}本を除く` : ""}）`,
            items: linked.map(({ pointId, shotId }) => ({ pointId: pointId!, shotId })),
          },
        })}
        className={cn(
          "flex h-14 w-full flex-col items-center justify-center rounded-md px-0.5 text-center outline-none transition-[filter] hover:brightness-95 focus-visible:ring-3 focus-visible:ring-ring/60 motion-reduce:transition-none",
          fill ? (fill.dark ? "text-white" : "text-foreground") : "border border-dashed bg-card text-foreground",
        )}
        style={fill ? { background: fill.background } : undefined}
        data-grid-cell={`${cell.stroke}:${cell.zone}`}
      >
        {text.kind === "percent" ? (
          <>
            <span className="font-numeric text-base font-semibold leading-none">{text.text}</span>
            <span className="mt-0.5 text-[10px] opacity-80">{cell.n}本</span>
          </>
        ) : (
          // "8本中" over "1本", so a narrow cell never breaks inside a count.
          <span className="text-[11px] leading-tight"><span className="inline-block">{cell.n}本中</span><span className="inline-block">{cell.m}本</span></span>
        )}
      </button>
    </td>
  );
}

/** Miss rate by stroke (columns) and contact zone (rows, net at the top); a cell opens its shots. */
export function ShotGrid({ page, player, open }: { page: AnalysisPage; player: PlayerCard; open: OpenDrawer }) {
  const full = page.byPlayer[player.id].grid;
  // Strokes and zones the player never played are left out.
  const grid = full === null || full.total === 0 ? full : trimGrid(full);
  return (
    <AnalysisSection id="shots" title="ショットと打った場所" estimated={grid?.estimated ?? false}>
      {grid === null ? (
        <p className="rounded-2xl border border-dashed bg-card p-4 text-sm text-muted-foreground">この試合では、ショットの種類と打った場所の集計がまだ作られていません。</p>
      ) : grid.total === 0 ? (
        <p className="rounded-2xl border border-dashed bg-card p-4 text-sm text-muted-foreground">{player.name}のショットで結果がわかったものはありません。</p>
      ) : (
        <div className="flex flex-col gap-2 rounded-2xl border bg-card p-3 sm:p-4">
          {/* With few strokes the cells stay a readable width instead of filling the page. */}
          <table className="w-full table-fixed border-separate border-spacing-1" style={{ maxWidth: `${6 + grid.rows[0].cells.length * 11}rem` }}>
            <caption className="sr-only">{player.name}のショットの種類と打った場所ごとのミス</caption>
            <thead>
              <tr>
                <th scope="col" className="w-16 sm:w-24"><span className="sr-only">打った場所</span></th>
                {grid.rows[0].cells.map(({ stroke }) => (
                  <th key={stroke} scope="col" className="text-[11px] leading-tight font-medium text-muted-foreground sm:text-xs">
                    <Lines lines={STROKE_SHORT[stroke]} />
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {grid.rows.map(({ zone, cells }) => (
                <tr key={zone}>
                  <th scope="row" className="pr-1 text-left text-[11px] leading-tight font-medium text-muted-foreground sm:text-xs">
                    <Lines lines={ZONE_SHORT[zone]} />
                  </th>
                  {cells.map((cell) => <Cell key={cell.stroke} cell={cell} player={player} open={open} />)}
                </tr>
              ))}
            </tbody>
          </table>
          <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-[11px] text-muted-foreground">
            <span className="flex items-center gap-1.5">
              ミス率 0%
              <span aria-hidden className="h-2.5 w-20 rounded-full" style={{ background: "linear-gradient(to right, var(--miss-low), var(--miss-high))" }} />
              {Math.round(SCALE_MAX * 100)}%以上
            </span>
            <span>{SMALL_SAMPLE}本未満は色を付けず「打った本数中ミスの本数」で表示</span>
          </div>
        </div>
      )}
    </AnalysisSection>
  );
}
