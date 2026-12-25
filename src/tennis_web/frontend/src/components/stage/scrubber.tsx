"use client";

import { type PointerEvent, type ReactNode, useEffect, useRef } from "react";

import type { PlaybackClock } from "@/lib/stage/clock";
import { cn } from "@/lib/utils";

/**
 * The time of a playback as a line. A finger or the mouse anywhere on it moves
 * the time there and drags it along; the slider under it serves the keyboard
 * and assistive technology. (Safari on an iPhone moves a slider only from
 * inside its small thumb, so the slider itself is not what a finger meets.)
 */
export function Scrubber({ clock, label, describe, marks, className }: {
  clock: PlaybackClock;
  label: string;
  /** The time in words. */
  describe: (time: number) => string;
  /** Marks on the line, placed by their share of it from the left. */
  marks: (place: (time: number) => string | null) => ReactNode;
  className?: string;
}) {
  const line = useRef<HTMLDivElement>(null);
  const slider = useRef<HTMLInputElement>(null);
  const span = clock.end - clock.start;

  // The time moves every frame, so it is written past React.
  useEffect(() => {
    const show = () => {
      const { time } = clock;
      line.current!.style.setProperty("--at", `${((time - clock.start) / span) * 100}%`);
      slider.current!.value = String(time);
      slider.current!.setAttribute("aria-valuetext", describe(time));
    };
    show();
    return clock.subscribe(show);
  }, [clock, span, describe]);

  const seek = ({ clientX }: PointerEvent) => {
    const { left, width } = line.current!.getBoundingClientRect();
    clock.seek(clock.start + Math.min(1, Math.max(0, (clientX - left) / width)) * span);
  };
  return (
    <div className={cn("relative h-5 cursor-pointer touch-none before:absolute before:-inset-x-1 before:-top-4 before:-bottom-1", className)}
      onPointerDown={(event) => {
        if (event.button !== 0) return;
        event.currentTarget.setPointerCapture(event.pointerId);
        clock.pause();
        seek(event);
      }}
      onPointerMove={(event) => event.currentTarget.hasPointerCapture(event.pointerId) && seek(event)}>
      <input ref={slider} type="range" min={clock.start} max={clock.end} step={0.01} defaultValue={clock.time} aria-label={label}
        onChange={(event) => clock.seek(Number(event.target.value))} className="peer pointer-events-none absolute inset-0 m-0 size-full opacity-0" />
      <span aria-hidden className="absolute inset-x-0 top-1/2 h-1 -translate-y-1/2 rounded-full bg-white/22" />
      <div ref={line} aria-hidden className="absolute inset-x-[7px] inset-y-0 *:absolute peer-focus-visible:[&>:last-child]:ring-4 peer-focus-visible:[&>:last-child]:ring-ring/60">
        {marks((time) => (time < clock.start || time > clock.end ? null : `${((time - clock.start) / span) * 100}%`))}
        <span className="top-1/2 -left-[7px] h-1 w-[calc(7px+var(--at))] -translate-y-1/2 rounded-full bg-primary" />
        <span className="top-1/2 left-(--at) size-3.5 -translate-1/2 rounded-full bg-foreground" />
      </div>
    </div>
  );
}
