"use client";

import { Columns2, Layers2, Pause, Play } from "lucide-react";
import { useEffect, useRef } from "react";

import { RADIO_FOCUS, useRovingRadios } from "@/components/controls/roving-radios";
import { type PlaybackClock, RATES } from "@/lib/stage/clock";
import type { FormLayout } from "@/lib/stage/form-scene";
import { cn } from "@/lib/utils";

import { CONTROL, RATE_LABEL, useClock } from "./replay-controls";
import { Scrubber } from "./scrubber";

const LAYOUTS = ["over", "beside"] as const satisfies readonly FormLayout[];
const LAYOUT: Record<FormLayout, { label: string; Icon: typeof Layers2 }> = {
  over: { label: "重ねる", Icon: Layers2 },
  beside: { label: "並べる", Icon: Columns2 },
};

/** "打点", or the seconds before and after it. */
function swingText(time: number): string {
  const tenths = Math.round(time * 100);
  return Math.abs(time) < 0.02 ? "打点" : `打点の${(Math.abs(tenths) / 100).toFixed(2)}秒${tenths < 0 ? "前" : "後"}`;
}

/** The playback bar of a swing: the time around the contact, its speed, and how the two figures stand. */
export function SwingControls({ clock, layout, onLayout }: {
  clock: PlaybackClock;
  layout: FormLayout;
  /** Null when only one figure is on the stage. */
  onLayout: ((layout: FormLayout) => void) | null;
}) {
  const playing = useClock(clock, ({ playing }) => playing);
  const rate = useClock(clock, ({ rate }) => rate);
  const atContact = useClock(clock, ({ time }) => Math.abs(time) < 0.02);
  const radio = useRovingRadios(LAYOUTS, layout, (next) => onLayout?.(next));
  const text = useRef<HTMLSpanElement>(null);

  // The time moves every frame, so it is written past React.
  useEffect(() => {
    const show = () => {
      if (text.current) text.current.textContent = Math.abs(clock.time) < 0.02 ? "" : swingText(clock.time);
    };
    show();
    return clock.subscribe(show);
  }, [clock]);

  return (
    <div className="pointer-events-auto flex items-center gap-1 rounded-2xl bg-black/55 py-1 pr-1.5 pl-2 text-foreground ring-1 ring-white/10 backdrop-blur-md sm:gap-2 sm:px-3" data-testid="swing-controls">
      <button type="button" aria-label={playing ? "止める" : "スイングを再生"} onClick={() => (playing ? clock.pause() : clock.play())}
        className={cn(CONTROL, "size-10 bg-primary text-primary-foreground hover:bg-primary/85")}>
        {playing ? <Pause className="size-5 fill-current" aria-hidden /> : <Play className="size-5 translate-x-px fill-current" aria-hidden />}
      </button>
      <Scrubber clock={clock} label="スイングの時刻" describe={swingText} className="ml-1 min-w-0 flex-1"
        marks={(place) => <span className="top-1/2 h-4 w-0.75 -translate-1/2 rounded-full bg-primary" style={{ left: place(0)! }} />} />
      <span ref={text} className="hidden w-26 text-center text-[11px] tabular-nums text-muted-foreground lg:block" />
      <button type="button" aria-pressed={atContact && !playing} onClick={() => { clock.pause(); clock.seek(0); }}
        className={cn(CONTROL, "h-10 px-2.5 text-xs font-medium hover:bg-white/10", atContact && !playing && "text-primary")}>
        打点
      </button>
      <button type="button" onClick={() => clock.setRate(RATES[(RATES.indexOf(rate) + 1) % RATES.length])} aria-label={`再生の速さ: ${RATE_LABEL[rate]}`}
        className={cn(CONTROL, "font-numeric h-10 min-w-10 px-1.5 text-xs font-medium hover:bg-white/10", rate !== 1 && "text-primary")}>
        {RATE_LABEL[rate]}
      </button>
      {onLayout && (
        <div role="radiogroup" aria-label="2人の並べ方" className="flex rounded-full bg-white/8 p-0.5">
          {LAYOUTS.map((id) => {
            const { label, Icon } = LAYOUT[id];
            return (
              <button key={id} type="button" {...radio(id)} aria-label={label} title={label}
                className={cn("flex h-10 items-center gap-1 rounded-full px-3 text-xs whitespace-nowrap transition-colors motion-reduce:transition-none", RADIO_FOCUS,
                  id === layout ? "bg-white font-semibold text-black" : "text-foreground/75 hover:text-foreground")}>
                <Icon className="size-4" aria-hidden /><span className="hidden sm:inline">{label}</span>
              </button>
            );
          })}
        </div>
      )}
    </div>
  );
}
