"use client";

import { KEY_NUMBERS, type KeyNumberSpec } from "@/lib/analysis/key-numbers";
import type { AnalysisPage } from "@/lib/analysis/page-model";
import type { PlayerCard } from "@/lib/analysis/players";
import { chosenPart } from "@/lib/analysis/section-parts";
import { shareText } from "@/lib/analysis/small-sample";
import { SIDE_COLOR } from "@/lib/format";
import { cn } from "@/lib/utils";

import type { SectionProps } from "./match-analysis";
import { AnalysisSection, CHOSEN, PART, SURFACE } from "./section";

/**
 * One number of all four players. A value counted from fewer than ten items
 * stays a count and gets no bar: it is never turned into a percentage.
 */
function Comparison({ spec, page, player }: { spec: KeyNumberSpec; page: AnalysisPage; player: PlayerCard }) {
  return (
    <figure className={cn(SURFACE, "flex flex-col gap-2 p-4")} data-testid="comparison">
      <figcaption className="text-xs text-muted-foreground">{spec.description}{spec.higherIsBetter ? "" : "。低いほどよい"}</figcaption>
      <ul className="flex flex-col gap-1.5">
        {page.players.map((other) => {
          const value = page.byPlayer[other.id].keyNumbers[spec.id];
          const text = value && shareText(value, spec.unit);
          const own = other.id === player.id;
          return (
            <li key={other.id} className="grid grid-cols-[minmax(0,5.5rem)_minmax(0,1fr)_4.5rem] items-center gap-3" data-comparison={other.id}>
              <span className={cn("truncate text-[13px]", own ? "font-semibold" : "text-muted-foreground")}>{other.name}</span>
              <span className="h-2 overflow-hidden rounded-full bg-white/6" aria-hidden>
                {text?.kind === "percent" && (
                  <span className="block h-full rounded-full" style={{ width: `${Math.max(text.value * 100, 1.5)}%`, background: other.side ? SIDE_COLOR[other.side] : "var(--muted-foreground)", opacity: own ? 1 : 0.45 }} />
                )}
              </span>
              <span className={cn("font-numeric text-right text-[13px]", own ? "font-semibold" : "text-muted-foreground")}>{text ? text.text : "記録なし"}</span>
            </li>
          );
        })}
      </ul>
    </figure>
  );
}

/** Exactly the key numbers that have a value for the player; the chosen one is compared and shown on the stage. */
export function KeyNumbers({ page, player, focus, setFocus }: SectionProps) {
  const values = page.byPlayer[player.id].keyNumbers;
  const shown = KEY_NUMBERS.filter((spec) => values[spec.id] !== null);
  if (shown.length === 0) return null;
  const part = chosenPart(page, player, "key-numbers", focus);
  const chosen = shown.find(({ id }) => id === part)!;
  return (
    <AnalysisSection id="key-numbers" title="キー数値" estimated={shown.some((spec) => values[spec.id]!.estimated)}>
      <ul className="grid grid-cols-2 gap-2 @2xl:grid-cols-4">
        {shown.map((spec) => {
          const value = values[spec.id]!;
          const text = shareText(value, spec.unit)!;
          return (
            <li key={spec.id}>
              <button type="button" aria-pressed={spec.id === chosen.id} onClick={() => setFocus(spec.id)} data-key-number={spec.id}
                className={cn(SURFACE, PART, "flex h-full w-full flex-col gap-2 p-4 text-left", spec.id === chosen.id && CHOSEN)}>
                <span className="text-[13px] leading-tight text-foreground/85">{spec.label}</span>
                <span className="mt-auto flex flex-wrap items-baseline gap-x-2 gap-y-1">
                  <span className={cn("font-numeric leading-none font-bold", text.kind === "percent" ? "text-[2.5rem]" : "text-2xl")}>{text.text}</span>
                  {text.kind === "percent" && <span className="font-numeric text-xs text-muted-foreground">{value.n}{spec.unit}中{value.m}{spec.unit}</span>}
                </span>
              </button>
            </li>
          );
        })}
      </ul>
      <Comparison spec={chosen} page={page} player={player} />
    </AnalysisSection>
  );
}
