"use client";

import { useRef, useState } from "react";

import { KEY_NUMBERS, type KeyNumberSpec } from "@/lib/analysis/key-numbers";
import type { AnalysisPage } from "@/lib/analysis/page-model";
import { RELATION_LABEL, relation, type PlayerCard } from "@/lib/analysis/players";
import { shareRatio, shareText } from "@/lib/analysis/small-sample";
import { cn } from "@/lib/utils";
import { AnalysisSection } from "./section";

const MARK_FILL = { A: "bg-side-a", B: "bg-side-b", none: "bg-muted-foreground" } as const;
const MARK_RING = { A: "border-side-a", B: "border-side-b", none: "border-muted-foreground" } as const;

/** A comparison mark: the selected player large, the partner a ring, an opponent a diamond. */
function Mark({ player, kind }: { player: PlayerCard; kind: "self" | "partner" | "opponent" | "unknown" }) {
  const side = player.side ?? "none";
  if (kind === "self") return <span className={cn("block size-4 rounded-full border-2 border-card shadow", MARK_FILL[side])} />;
  if (kind === "opponent") return <span className={cn("block size-2.5 rotate-45 rounded-[2px]", MARK_FILL[side])} />;
  return <span className={cn("block size-3 rounded-full border-2 bg-card", MARK_RING[side])} />;
}

/**
 * The selected player's value on a 0–100% scale with the other players of
 * the match as small marks. Only values counted from ten items or more are
 * placed: a smaller count is never turned into a percentage.
 */
function ComparisonScale({ spec, page, player }: { spec: KeyNumberSpec; page: AnalysisPage; player: PlayerCard }) {
  const [shown, setShown] = useState<string | null>(null);
  // A tap also sends focus and mouse events, and the browser may report the mouse as gone right after it.
  // So only a real mouse shows and hides by passing over, and a second tap hides what the first one showed.
  const wasShown = useRef(false);
  const marks = page.players.flatMap((other) => {
    const value = page.byPlayer[other.id].keyNumbers[spec.id];
    const ratio = value === null ? null : shareRatio(value);
    if (ratio === null) return [];
    const kind = relation(player, other);
    return [{ other, ratio, kind, text: `${other.name}（${RELATION_LABEL[kind]}）${Math.round(ratio * 100)}%` }];
  });
  // The selected mark is drawn last, on top.
  marks.sort((a, b) => Number(a.kind === "self") - Number(b.kind === "self"));
  const tip = marks.find(({ other }) => other.id === shown);
  return (
    <div className="relative mt-1 h-7" data-testid="comparison-scale">
      <div className="absolute inset-x-0 top-1/2 h-1 -translate-y-1/2 rounded-full bg-muted" />
      {marks.map(({ other, ratio, kind, text }) => (
        <button
          key={other.id}
          type="button"
          aria-label={text}
          data-relation={kind}
          onPointerDown={(event) => {
            wasShown.current = event.pointerType !== "mouse" && shown === other.id;
          }}
          onClick={() => {
            setShown(wasShown.current ? null : other.id);
            wasShown.current = false;
          }}
          onPointerEnter={(event) => event.pointerType === "mouse" && setShown(other.id)}
          onPointerLeave={(event) => event.pointerType === "mouse" && setShown(null)}
          onFocus={() => setShown(other.id)}
          onBlur={() => setShown(null)}
          className="absolute top-1/2 grid size-6 -translate-x-1/2 -translate-y-1/2 place-items-center rounded-full outline-none focus-visible:ring-2 focus-visible:ring-ring/60"
          style={{ left: `${ratio * 100}%` }}
        >
          <Mark player={other} kind={kind} />
        </button>
      ))}
      {tip && (
        // Its own point at the mark's percentage is put on the mark, so it never leaves the scale at either end.
        <span
          role="tooltip"
          className="pointer-events-none absolute bottom-full z-10 w-max max-w-full rounded-md bg-foreground px-2 py-1 text-[11px] text-background"
          style={{ left: `${tip.ratio * 100}%`, transform: `translateX(-${tip.ratio * 100}%)` }}
        >
          {tip.text}
        </span>
      )}
    </div>
  );
}

function KeyNumberTile({ spec, page, player }: { spec: KeyNumberSpec; page: AnalysisPage; player: PlayerCard }) {
  const value = page.byPlayer[player.id].keyNumbers[spec.id]!;
  const text = shareText(value, spec.unit)!;
  return (
    <li className="flex flex-col gap-1 rounded-2xl border bg-card p-4" data-key-number={spec.id}>
      <span className="text-sm font-medium">{spec.label}</span>
      <span className={cn("font-numeric font-semibold leading-none", text.kind === "percent" ? "text-4xl" : "text-2xl")}>{text.text}</span>
      <span className="text-xs text-muted-foreground">
        {text.kind === "percent" ? `${value.n}${spec.unit}中${value.m}${spec.unit} · ` : ""}{spec.description}
      </span>
      <ComparisonScale spec={spec} page={page} player={player} />
    </li>
  );
}

/** Exactly the four key numbers that have a value for the player. */
export function KeyNumbers({ page, player }: { page: AnalysisPage; player: PlayerCard }) {
  const values = page.byPlayer[player.id].keyNumbers;
  const shown = KEY_NUMBERS.filter((spec) => values[spec.id] !== null);
  if (shown.length === 0) return null;
  return (
    <AnalysisSection id="key-numbers" title="キー数値" estimated={shown.some((spec) => values[spec.id]!.estimated)}>
      <ul className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
        {shown.map((spec) => <KeyNumberTile key={spec.id} spec={spec} page={page} player={player} />)}
      </ul>
      <p className="flex flex-wrap items-center gap-x-3 gap-y-1 text-[11px] text-muted-foreground" aria-hidden>
        <span className="flex items-center gap-1"><Mark player={player} kind="self" />{player.name}</span>
        <span className="flex items-center gap-1"><Mark player={player} kind="partner" />パートナー</span>
        <span className="flex items-center gap-1">
          <Mark player={page.players.find((other) => relation(player, other) === "opponent") ?? player} kind="opponent" />相手
        </span>
        <span>（10本・10点未満は印を置きません）</span>
      </p>
    </AnalysisSection>
  );
}
