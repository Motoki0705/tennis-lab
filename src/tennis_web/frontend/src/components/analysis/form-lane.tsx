"use client";

import { type KeyboardEvent, type PointerEvent, useMemo, useRef } from "react";

import { FORM_MEASURES, type FormMeasureId, type FormScale, formValue } from "@/lib/analysis/form";
import type { FormSet } from "@/lib/analysis/form-study";
import { cn } from "@/lib/utils";

interface LaneDot {
  shotId: string;
  value: number;
  /** Place along the lane, 0 to 1, and steps above or below its middle. */
  at: number;
  row: number;
}

/** Rows a dot may take beside the middle one, nearest first. */
const ROWS = [0, 1, -1, 2, -2];
/** How near two dots may come in one row, as a share of the lane. */
const GAP = 0.03;

/** The dots of a set in the order of their values, stacked where they would cover each other. */
function laneDots(shots: FormSet["shots"], id: FormMeasureId, { min, max }: FormScale): LaneDot[] {
  const last = new Map<number, number>();
  return shots.flatMap(({ shotId, values }) => (values[id] === undefined ? [] : [{ shotId, value: values[id] }]))
    .sort((a, b) => a.value - b.value)
    .map(({ shotId, value }) => {
      const at = (value - min) / (max - min);
      const row = ROWS.find((candidate) => at - (last.get(candidate) ?? -Infinity) >= GAP) ?? 0;
      last.set(row, at);
      return { shotId, value, at, row };
    });
}

const STEPS: Record<string, number> = { ArrowRight: 1, ArrowUp: 1, ArrowLeft: -1, ArrowDown: -1, Home: -Infinity, End: Infinity };

/** Every shot of a set as a dot on one scale. The large dot stands on the 3D stage; another one is chosen by a tap, a drag or the arrow keys. */
export function Lane({ of, set, id, scale, middle, onPick }: {
  of: "a" | "b";
  set: FormSet;
  id: FormMeasureId;
  scale: FormScale;
  /** The median, marked as a bar; null for a lane that compares single shots. */
  middle: number | null;
  onPick: (shotId: string) => void;
}) {
  const dots = useMemo(() => laneDots(set.shots, id, scale), [set.shots, id, scale]);
  const pressed = useRef<{ x: number; moved: boolean } | null>(null);
  const index = dots.findIndex(({ shotId }) => shotId === set.shown.shotId);
  const pick = (next: LaneDot | undefined) => {
    if (next && next.shotId !== set.shown.shotId) onPick(next.shotId);
  };
  const near = ({ currentTarget, clientX }: PointerEvent<HTMLElement>) => {
    const box = currentTarget.getBoundingClientRect();
    const at = (clientX - box.left) / box.width;
    return dots.reduce<LaneDot | undefined>((best, dot) => (best === undefined || Math.abs(dot.at - at) < Math.abs(best.at - at) ? dot : best), undefined);
  };
  const onKeyDown = (event: KeyboardEvent) => {
    const step = STEPS[event.key];
    if (step === undefined) return;
    event.preventDefault();
    pick(dots[Math.min(dots.length - 1, Math.max(0, index + step))]);
  };
  return (
    <div
      role="slider"
      tabIndex={0}
      aria-label={`${set.label}の${FORM_MEASURES[id].label}。3Dに出す打球`}
      aria-valuemin={1}
      aria-valuemax={Math.max(dots.length, 1)}
      aria-valuenow={Math.max(index + 1, 1)}
      aria-valuetext={index < 0 ? "3Dに出ている打球では測れていません" : `${formValue(id, dots[index].value)}（小さい順に${dots.length}本中${index + 1}番目）`}
      onKeyDown={onKeyDown}
      onPointerDown={(event) => {
        pressed.current = { x: event.clientX, moved: false };
        event.currentTarget.setPointerCapture(event.pointerId);
      }}
      onPointerMove={(event) => {
        // A swipe up or down scrolls the page and never reaches here; a drag along the lane goes through the shots.
        if (!pressed.current || (!pressed.current.moved && Math.abs(event.clientX - pressed.current.x) < 5)) return;
        pressed.current.moved = true;
        pick(near(event));
      }}
      onPointerUp={(event) => {
        if (pressed.current && !pressed.current.moved) pick(near(event));
        pressed.current = null;
      }}
      onPointerCancel={() => { pressed.current = null; }}
      className="relative h-8 cursor-pointer touch-pan-y rounded-md outline-none focus-visible:ring-3 focus-visible:ring-ring/60"
      data-lane={of}
      data-shown-shot={set.shown.shotId}
    >
      <span aria-hidden className="absolute inset-x-0 top-1/2 h-px bg-white/10" />
      {middle !== null && (
        <span aria-hidden className={cn("absolute inset-y-1 w-0.75 -translate-x-1/2 rounded-full", of === "a" ? "bg-primary" : "bg-other")}
          style={{ left: `${((middle - scale.min) / (scale.max - scale.min)) * 100}%` }} />
      )}
      {dots.map((dot, i) => (
        <span key={dot.shotId} aria-hidden data-form-dot={dot.shotId}
          className={cn("absolute top-1/2 -translate-x-1/2 -translate-y-1/2 rounded-full",
            i === index ? "z-10 size-3.5 ring-2 ring-card" : "size-1.75",
            of === "a" ? (i === index ? "bg-primary" : "bg-primary/45") : i === index ? "border-3 border-other bg-card" : "border-[1.5px] border-other/60")}
          style={{ left: `${dot.at * 100}%`, marginTop: `${(i === index ? 0 : dot.row) * 5}px` }} />
      ))}
    </div>
  );
}
