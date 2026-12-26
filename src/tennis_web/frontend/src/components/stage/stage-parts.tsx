"use client";

import type { ReactNode } from "react";

import { PlayerAvatar } from "@/components/analysis/player-avatar";
import { RADIO_FOCUS, useRovingRadios } from "@/components/controls/roving-radios";
import type { PlayerCard } from "@/lib/analysis/players";
import type { FormScene } from "@/lib/stage/form-scene";
import { PAIR_COLOR } from "@/lib/stage/palette";
import type { FloorZone, ShotScene } from "@/lib/stage/scene";
import { cn } from "@/lib/utils";

import type { LabelBoard } from "./labels";

/** The surface of everything that floats over the stage. */
export const GLASS = "bg-black/50 ring-1 ring-white/10 backdrop-blur-md";
const SHADE = "[text-shadow:0_1px_8px_rgb(0_0_0/0.9)]";
/** A soft dark ground under text that bright lines and figures pass behind; for an element with a stacking context of its own. */
const GROUND = "before:absolute before:-inset-1 before:-z-1 before:rounded-lg before:bg-black/50 before:blur-sm";
/** Lines end at a space or a mark, not within a word, as long as the words fit. */
const WHOLE_WORDS = "[overflow-wrap:anywhere] break-keep";

export interface ViewOption<T extends string> {
  id: T;
  /** On the button, and in full for assistive technology. */
  short: string;
  name: string;
}

export function ViewSwitch<T extends string>({ value, options, onChange }: { value: T; options: readonly ViewOption<T>[]; onChange: (view: T) => void }) {
  const radio = useRovingRadios(options.map(({ id }) => id), value, onChange);
  return (
    <div role="radiogroup" aria-label="視点" className={cn("pointer-events-auto flex rounded-full p-0.5", GLASS)}>
      {options.map(({ id, short, name }) => (
        <button key={id} type="button" {...radio(id)} aria-label={name} title={name}
          className={cn("h-9 rounded-full px-2.5 text-xs whitespace-nowrap transition-colors motion-reduce:transition-none sm:px-3.5 sm:text-[13px] @max-[24rem]/stage:px-2", RADIO_FOCUS,
            id === value ? "bg-white font-semibold text-black" : "text-foreground/75 hover:text-foreground")}>
          {short}
        </button>
      ))}
    </div>
  );
}

export function Caption({ title, note, children }: { title: string; note: string | null; children?: ReactNode }) {
  return (
    <div className={cn("min-w-0", SHADE, WHOLE_WORDS)}>
      <p className="line-clamp-2 text-[15px] leading-tight font-semibold text-balance lg:text-xl" data-testid="stage-title">{title}</p>
      {children}
      {note && <p className="mt-0.5 line-clamp-2 text-[11px] leading-snug text-pretty text-muted-foreground lg:text-xs">{note}</p>}
    </div>
  );
}

/** The colours of the lines. One that a part of the floor already names in its own colour is left out. */
export function ToneLegend({ scene }: { scene: ShotScene }) {
  const tones = scene.tones.filter(({ id }) => scene.zones.every((zone) => zone.id !== id));
  if (tones.length === 0) return null;
  return (
    <ul className={cn("relative isolate flex flex-wrap gap-x-3.5 gap-y-1 text-[11px] lg:text-[13px]", SHADE, GROUND)} aria-label="線の色">
      {tones.map(({ id, label, color, count }) => (
        <li key={id} className="flex items-center gap-1.5">
          <span aria-hidden className="h-0.75 w-4 rounded-full" style={{ background: color }} />
          {label}<span className="font-numeric text-muted-foreground">{count}</span>
        </li>
      ))}
    </ul>
  );
}

/** Who the two figures of a form scene are. */
export function SetLegend({ scene }: { scene: FormScene }) {
  return (
    <ul className="mt-1 flex flex-wrap gap-x-3 gap-y-0.5 text-xs lg:text-[13px]" aria-label="3Dに出ている打球">
      {scene.actors.map(({ key, label }) => <li key={key} className="flex items-center gap-1.5"><SetMark of={key} />{label}</li>)}
    </ul>
  );
}

/** The mark of a set of shots in a comparison: the first is filled, the second a ring. */
export function SetMark({ of, className }: { of: "a" | "b"; className?: string }) {
  return <span aria-hidden className={cn("size-2.5 shrink-0 rounded-full", of === "a" ? "bg-primary" : "border-2 border-other", className)} />;
}

/** The players' names over their heads. On a low stage the others carry the mark they have in the bar above, unless their pair shares it. */
export function PlayerTags({ players, selectedId, board }: { players: readonly PlayerCard[]; selectedId: string | null; board: LabelBoard }) {
  return players.map((player) => {
    const marked = player.id !== selectedId && players.every(({ id, side, initial }) => id === player.id || side !== player.side || initial !== player.initial);
    return (
      <div key={player.id} ref={board.ref(`player:${player.id}`)} className="pointer-events-none absolute top-0 left-0 z-1 flex" aria-hidden data-testid="player-tag">
        {marked && <PlayerAvatar player={player} size="xs" className="-translate-x-1/2 -translate-y-full ring-1 ring-black/50 high-stage:hidden" />}
        <span className={cn("-translate-x-1/2 -translate-y-full items-center gap-1 rounded-full px-1.5 py-0.5 text-[10px] leading-3.5 font-medium whitespace-nowrap lg:px-2 lg:text-[11px] lg:leading-4",
          marked ? "hidden high-stage:flex" : "flex", player.id === selectedId ? "bg-primary text-primary-foreground" : "bg-black/55 text-foreground ring-1 ring-white/10")}>
          {player.side && <span className="size-1.5 rounded-full" style={{ background: player.id === selectedId ? "currentColor" : PAIR_COLOR[player.side] }} />}
          {player.name}
        </span>
      </div>
    );
  });
}

/**
 * The number of a part of the floor on its point on the ground, under its name.
 * Where there is no room for the names they are only read out: in the 3D where
 * `data-crowded` is set, in the drawing (`flat`) on a low stage.
 */
export function ZoneText({ zone, flat = false }: { zone: FloorZone; flat?: boolean }) {
  return (
    <p className={cn("flex w-max -translate-1/2 flex-col items-center leading-tight whitespace-nowrap", SHADE, GROUND)} data-testid="zone">
      <span className={cn("text-[10px] text-foreground/80 lg:text-[11px]", flat ? "sr-only high-stage:not-sr-only" : "in-data-crowded:absolute in-data-crowded:opacity-0")}>{zone.title}</span>
      <span className={cn("font-numeric font-semibold lg:text-lg", flat ? "text-[10px] high-stage:text-[13px]" : "text-[13px]", zone.marked && "text-primary")}>{zone.value}</span>
    </p>
  );
}

export function ZoneLabels({ scene, board }: { scene: ShotScene; board: LabelBoard }) {
  return scene.zones.map((zone) => (
    <div key={zone.id} ref={board.ref(`zone:${zone.id}`)} className="pointer-events-none absolute top-0 left-0"><ZoneText zone={zone} /></div>
  ));
}

/** The number of a measure, standing on its point or hanging below it. */
export function MeasureTag({ of, value, below = false }: { of: "a" | "b"; value: string; below?: boolean }) {
  return (
    <div className={cn("w-max -translate-x-1/2", below ? "pt-2.5" : "-translate-y-full pb-2.5")}>
      <span className="flex items-center gap-1.5 rounded-lg bg-black/70 px-2 py-0.5 text-sm leading-5 font-semibold whitespace-nowrap ring-1 ring-white/15 lg:text-base">
        <SetMark of={of} /><span className="font-numeric">{value}</span>
      </span>
    </div>
  );
}

/** The numbers of the measure at its lines, the way to the net, and names over figures that stand apart. */
export function FormLabels({ scene, values, named, board }: { scene: FormScene; values: Record<"a" | "b", string | null>; named: boolean; board: LabelBoard }) {
  return (
    <>
      {named && scene.actors.map(({ key, label }) => (
        <div key={key} ref={board.ref(`player:form-${key}`)} className="pointer-events-none absolute top-0 left-0" aria-hidden>
          <span className="flex -translate-x-1/2 -translate-y-full items-center gap-1.5 rounded-full bg-black/55 px-2 py-0.5 text-[11px] leading-4 font-medium whitespace-nowrap ring-1 ring-white/10 lg:text-xs">
            <SetMark of={key} className="size-2" />{label}
          </span>
        </div>
      ))}
      {scene.actors.map(({ key }) => (
        <div key={key} ref={board.ref(`measure:${key}`)} className="pointer-events-none absolute top-0 left-0" data-testid={`measure-${key}`}>
          {values[key] !== null && <MeasureTag of={key} value={values[key]} />}
        </div>
      ))}
      <div ref={board.ref("net")} className="pointer-events-none absolute top-0 left-0" aria-hidden>
        <span className={cn("block -translate-x-1/2 -translate-y-1/2 text-[11px] whitespace-nowrap text-foreground/70", SHADE)}>ネット</span>
      </div>
    </>
  );
}
