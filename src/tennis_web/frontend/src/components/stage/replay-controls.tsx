"use client";

import { ChevronFirst, ChevronLast, Pause, Play } from "lucide-react";
import { useEffect, useRef, useSyncExternalStore } from "react";

import type { ShotView } from "@/lib/analysis/page-model";
import { type PlaybackClock, type Rate, RATES } from "@/lib/stage/clock";
import { PAIR_COLOR } from "@/lib/stage/palette";
import { clockText, goToShot, shotAt } from "@/lib/stage/replay";
import { cn } from "@/lib/utils";

export const RATE_LABEL: Record<Rate, string> = { 1: "1倍", 0.5: "1/2", 0.25: "1/4" };

/** A value of the clock; the component renders again only when it changes. */
export function useClock<T extends string | number | boolean | null>(clock: PlaybackClock, pick: (clock: PlaybackClock) => T): T {
  return useSyncExternalStore(clock.subscribe, () => pick(clock), () => pick(clock));
}

/** A round button of a playback bar. */
export const CONTROL = "grid shrink-0 place-items-center rounded-full outline-none transition-colors focus-visible:ring-3 focus-visible:ring-ring/60 disabled:opacity-35 motion-reduce:transition-none";

/** The playback bar of a point: its shots on a timeline, the shot in play in words, and the speed. */
export function ReplayControls({ clock, shots, onShot }: {
  clock: PlaybackClock;
  shots: readonly ShotView[];
  /** The shot now in play, for the list beside the stage; undefined when the playback is gone. */
  onShot: (shotId: string | null | undefined) => void;
}) {
  const playing = useClock(clock, ({ playing }) => playing);
  const rate = useClock(clock, ({ rate }) => rate);
  const shotId = useClock(clock, ({ toward }) => shotAt(shots, toward)?.id ?? null);
  const index = shots.findIndex(({ id }) => id === shotId);
  const shot = index < 0 ? null : shots[index];
  const span = clock.end - clock.start;
  const slider = useRef<HTMLInputElement>(null);
  const text = useRef<HTMLSpanElement>(null);

  const report = useRef(onShot);
  useEffect(() => {
    report.current = onShot;
  }, [onShot]);
  useEffect(() => report.current(shotId), [shotId]);
  useEffect(() => () => report.current(undefined), []);

  // The time moves every frame, so it is written past React.
  useEffect(() => {
    const show = () => {
      const { time } = clock;
      if (slider.current) {
        slider.current.value = String(time);
        slider.current.style.setProperty("--at", `${((time - clock.start) / span) * 100}%`);
        const on = shotAt(shots, clock.toward);
        slider.current.setAttribute("aria-valuetext", `${clockText(time - clock.start)}${on ? `、${on.index}球目` : ""}`);
      }
      if (text.current) text.current.textContent = `${clockText(time - clock.start)} / ${clockText(span)}`;
    };
    show();
    return clock.subscribe(show);
  }, [clock, shots, span]);

  const previous = shots[index - 1] ?? null;
  const next = shots[index + 1] ?? null;
  return (
    <div className="pointer-events-auto flex flex-col gap-1.5 rounded-2xl bg-black/55 px-3 pt-2.5 pb-2 text-foreground ring-1 ring-white/10 backdrop-blur-md" data-testid="replay-controls">
      <div className="relative h-5">
        {shots.map(({ id, timeSec, hitterSide }) => {
          const at = (timeSec - clock.start) / span;
          return at < 0 || at > 1 ? null : (
            <span key={id} aria-hidden className={cn("pointer-events-none absolute top-0 h-1.5 w-0.75 -translate-x-1/2 rounded-full", id === shotId && "h-2.5")}
              style={{ left: `calc(7px + ${at} * (100% - 14px))`, background: hitterSide === null ? "var(--muted-foreground)" : PAIR_COLOR[hitterSide] }} />
          );
        })}
        <input ref={slider} type="range" min={clock.start} max={clock.end} step={0.01} defaultValue={clock.time} aria-label="再生位置"
          onPointerDown={() => clock.pause()} onChange={(event) => clock.seek(Number(event.target.value))} className="stage-range absolute inset-x-0 bottom-0" />
      </div>
      <div className="flex items-center gap-1.5">
        <button type="button" aria-label={playing ? "止める" : "再生"} onClick={() => (playing ? clock.pause() : clock.play())}
          className={cn(CONTROL, "size-11 bg-primary text-primary-foreground hover:bg-primary/85")}>
          {playing ? <Pause className="size-5 fill-current" aria-hidden /> : <Play className="size-5 translate-x-px fill-current" aria-hidden />}
        </button>
        <button type="button" aria-label="前の球" disabled={previous === null} onClick={() => previous && goToShot(clock, previous)} className={cn(CONTROL, "size-9 hover:bg-white/10")}>
          <ChevronFirst className="size-5" aria-hidden />
        </button>
        <button type="button" aria-label="次の球" disabled={next === null} onClick={() => next && goToShot(clock, next)} className={cn(CONTROL, "size-9 hover:bg-white/10")}>
          <ChevronLast className="size-5" aria-hidden />
        </button>
        <p className="min-w-0 flex-1 px-1 leading-tight" data-testid="replay-shot">
          {shot === null ? (
            <span className="text-xs text-muted-foreground">{shots.length}球のラリー</span>
          ) : (
            <>
              <span className="flex items-baseline gap-1.5 text-[13px] font-medium">
                <span className="font-numeric shrink-0 text-muted-foreground">{shot.index}/{shots.length}</span>
                <span className="truncate">{shot.hitterName ?? "打った人は不明"}</span>
              </span>
              <span className="block truncate text-[11px] text-muted-foreground">
                {shot.label}{shot.speedKmh !== null && <span className="font-numeric"> · {shot.speedKmh} km/h</span>} · {shot.result}
              </span>
            </>
          )}
        </p>
        <span ref={text} className="hidden shrink-0 text-[11px] tabular-nums text-muted-foreground sm:block" />
        <button type="button" onClick={() => clock.setRate(RATES[(RATES.indexOf(rate) + 1) % RATES.length])} aria-label={`再生の速さ: ${RATE_LABEL[rate]}`}
          className={cn(CONTROL, "font-numeric h-9 min-w-12 px-2 text-xs font-medium hover:bg-white/10", rate !== 1 && "text-primary")}>
          {RATE_LABEL[rate]}
        </button>
      </div>
    </div>
  );
}
