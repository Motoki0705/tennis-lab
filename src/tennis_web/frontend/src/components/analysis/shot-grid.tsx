"use client";

import { chosenPart } from "@/lib/analysis/section-parts";
import { cellKey, type GridCell, trimGrid } from "@/lib/analysis/shot-grid";
import { shareText, SMALL_SAMPLE } from "@/lib/analysis/small-sample";
import { ZONE_LABEL } from "@/lib/contract/shot-analysis";
import type { AnalysisStroke, ContactZone } from "@/lib/contract/types";
import { STROKE_LABEL } from "@/lib/format";
import { cn } from "@/lib/utils";

import type { SectionProps } from "./match-analysis";
import { AnalysisSection, EmptyNote, PartRow, SURFACE } from "./section";

const STROKE_SHORT: Record<AnalysisStroke, [string, string?]> = {
  forehand: ["フォア"],
  backhand: ["バック"],
  volley_forehand: ["フォア", "ボレー"],
  volley_backhand: ["バック", "ボレー"],
  smash: ["スマッ", "シュ"],
};

const ZONE_SHORT: Record<ContactZone, [string, string?]> = {
  net_front: ["ネット前"],
  service_line: ["サービス", "ライン付近"],
  midcourt: ["中間"],
  baseline: ["ベースライン", "付近"],
  behind_baseline: ["ベースライン", "の後ろ"],
};

/** The colour scale tops out here, so ordinary rates still differ. */
const SCALE_MAX = 0.5;

/** Fill of a counted cell: the violet ramp by miss rate, and whether dark text reads better on it. Small cells are not coloured. */
function missFill(rate: number): { background: string; darkText: boolean } {
  const t = Math.min(Math.max(rate / SCALE_MAX, 0), 1);
  return { background: `color-mix(in oklab, var(--miss-low), var(--miss-high) ${Math.round(t * 100)}%)`, darkText: t > 0.62 };
}

function Lines({ lines }: { lines: [string, string?] }) {
  return <>{lines[0]}{lines[1] && <><br />{lines[1]}</>}</>;
}

function Cell({ cell, chosen, onChoose }: { cell: GridCell; chosen: boolean; onChoose: () => void }) {
  const text = shareText({ n: cell.n, m: cell.m }, "本");
  if (text === null) return <td className="rounded-lg bg-white/2" />;
  const fill = text.kind === "percent" ? missFill(text.value) : null;
  return (
    <td className="p-0">
      <button
        type="button"
        aria-pressed={chosen}
        aria-label={`${STROKE_LABEL[cell.stroke]}・${ZONE_LABEL[cell.zone]}: ${cell.n}本中ミス${cell.m}本${text.kind === "percent" ? `（${text.text}）` : ""}`}
        onClick={onChoose}
        className={cn(
          "flex h-13 w-full flex-col items-center justify-center rounded-lg px-0.5 text-center outline-none transition-[filter,box-shadow] hover:brightness-125 focus-visible:ring-3 focus-visible:ring-ring/60 motion-reduce:transition-none",
          fill ? (fill.darkText ? "text-black" : "text-white") : "bg-white/4 text-foreground/85",
          chosen && "ring-2 ring-primary",
        )}
        style={fill ? { background: fill.background } : undefined}
        data-grid-cell={cellKey(cell)}
      >
        {text.kind === "percent" ? (
          <>
            <span className="font-numeric text-base leading-none font-semibold">{text.text}</span>
            <span className="mt-0.5 text-[10px] opacity-80">{cell.n}本</span>
          </>
        ) : (
          // "8本中" over "1本", so a narrow cell never breaks inside a count.
          <span className="font-numeric text-[11px] leading-tight"><span className="inline-block">{cell.n}本中</span><span className="inline-block">{cell.m}本</span></span>
        )}
      </button>
    </td>
  );
}

/** Miss rate by stroke (columns) and contact zone (rows, net at the top); a cell puts its shots on the stage. */
export function ShotGrid({ page, player, open, focus, setFocus }: SectionProps) {
  const full = page.byPlayer[player.id].grid;
  // Strokes and zones the player never played are left out.
  const grid = full === null || full.total === 0 ? full : trimGrid(full);
  const cells = grid?.rows.flatMap((row) => row.cells) ?? [];
  const part = chosenPart(page, player, "shots", focus);
  const chosen = cells.find((cell) => cellKey(cell) === part) ?? null;
  const shown = chosen ? [chosen] : cells;
  const count = shown.reduce((sum, { n, m }) => ({ n: sum.n + n, m: sum.m + m }), { n: 0, m: 0 });
  const items = shown.flatMap(({ shots }) => shots).flatMap(({ pointId, shotId, miss }) => (pointId === null || (!chosen && !miss) ? [] : [{ pointId, shotId }]));
  const name = chosen ? `${STROKE_LABEL[chosen.stroke]}・${ZONE_LABEL[chosen.zone]}` : "すべてのショット";
  return (
    <AnalysisSection id="shots" title="ショットと打った場所" estimated={grid?.estimated ?? false}>
      {grid === null ? (
        <EmptyNote>この試合では、ショットの種類と打った場所の集計がまだ作られていません。</EmptyNote>
      ) : grid.total === 0 ? (
        <EmptyNote>{player.name}のショットで結果がわかったものはありません。</EmptyNote>
      ) : (
        <>
          <div className={cn(SURFACE, "flex flex-col gap-2.5 p-3")}>
            {/* With few strokes the cells stay a readable width instead of filling the page. */}
            <table className="w-full table-fixed border-separate border-spacing-1" style={{ maxWidth: `${6 + grid.rows[0].cells.length * 11}rem` }}>
              <caption className="sr-only">{player.name}のショットの種類と打った場所ごとのミス</caption>
              <thead>
                <tr>
                  <th scope="col" className="w-18 @md:w-22"><span className="sr-only">打った場所</span></th>
                  {grid.rows[0].cells.map(({ stroke }) => (
                    <th key={stroke} scope="col" className="pb-1 text-[11px] leading-tight font-medium text-muted-foreground">
                      <Lines lines={STROKE_SHORT[stroke]} />
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {grid.rows.map(({ zone, cells: row }) => (
                  <tr key={zone}>
                    <th scope="row" className="pr-1 text-left text-[11px] leading-tight font-medium text-muted-foreground">
                      <Lines lines={ZONE_SHORT[zone]} />
                    </th>
                    {row.map((cell) => (
                      <Cell key={cell.stroke} cell={cell} chosen={cell === chosen} onChoose={() => setFocus(cell === chosen ? null : cellKey(cell))} />
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
            <div className="flex flex-wrap items-center gap-x-3 gap-y-1 px-1 text-[11px] text-muted-foreground">
              <span className="flex items-center gap-1.5">
                ミス率 0%
                <span aria-hidden className="h-2 w-16 rounded-full" style={{ background: "linear-gradient(to right, var(--miss-low), var(--miss-high))" }} />
                {Math.round(SCALE_MAX * 100)}%以上
              </span>
              <span>{SMALL_SAMPLE}本未満は「打った本数中ミスの本数」</span>
            </div>
          </div>
          <PartRow label={name} detail={`${count.n}本中ミス${count.m}本`} title={`${player.name}の${chosen ? name : "ミス"}（${items.length}本）`} items={items} open={open} />
        </>
      )}
    </AnalysisSection>
  );
}
