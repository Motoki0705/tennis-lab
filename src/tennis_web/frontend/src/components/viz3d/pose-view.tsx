"use client";

import { Pause, Play } from "lucide-react";
import dynamic from "next/dynamic";
import { useEffect, useMemo, useRef, useState } from "react";

import type { PanelLayout } from "@/lib/viz3d/panels";
import { STAGE } from "@/lib/viz3d/palette";
import { JOINT_INDEX, POSE_PROBLEM_LABEL, poseProblem, type PoseSequence, samplePose, timeRange } from "@/lib/viz3d/skeleton";
import type { ViewFocus, ViewPreset } from "@/lib/viz3d/view";

import { LegendChip, Segmented } from "./controls";
import { backViewWidth, PoseBackView } from "./fallback/top-views";
import { useReducedMotion } from "./use-media";
import { VizFrame } from "./viz-frame";

const PoseScene = dynamic(() => import("./scenes/pose-scene"), { ssr: false });

const SPEEDS = [
  { id: "0.25", label: "1/4" },
  { id: "0.5", label: "1/2" },
  { id: "1", label: "等速" },
] as const;

export interface PoseViewProps {
  title: string;
  /** Sequences to compare; times are seconds from the contact (t = 0). */
  sequences: readonly PoseSequence[];
  /** Times drawn as faint stick figures (e.g. the contact). */
  ghostTimes?: readonly number[];
  initialView?: ViewPreset;
  height?: string;
  showPerf?: boolean;
}

type Mode = "overlay" | "panels";

/**
 * Body pose as a joint skeleton (no mesh) with a time slider. Several swings
 * can be overlaid or shown in synchronised panels; the camera centres on the
 * first player.
 */
export function PoseView({ title, sequences, ghostTimes = [0], initialView = "side", height, showPerf }: PoseViewProps) {
  const reducedMotion = useReducedMotion();
  const valid = useMemo(() => sequences.filter((s) => poseProblem(s) === null), [sequences]);
  const invalid = useMemo(
    () => sequences.flatMap((s) => {
      const problem = poseProblem(s);
      return problem ? [{ id: s.id, label: s.label, problem }] : [];
    }),
    [sequences],
  );
  const range = useMemo(() => timeRange(valid), [valid]);
  const [time, setTime] = useState(() => (range ? Math.min(Math.max(0, range.start), range.end) : 0));
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState<(typeof SPEEDS)[number]["id"]>("0.25");
  // Side by side reads more clearly at first; overlaying shows timing differences on request.
  const [mode, setMode] = useState<Mode>("panels");
  const [ghosts, setGhosts] = useState(true);

  // Playback advances the shared time; it only starts on the user's request, never by itself.
  const last = useRef<number | null>(null);
  useEffect(() => {
    if (!playing || !range) return;
    let raf = 0;
    const tick = (now: number) => {
      const dt = last.current === null ? 0 : (now - last.current) / 1000;
      last.current = now;
      setTime((t) => {
        const next = t + dt * Number(speed);
        return next > range.end ? range.start : next;
      });
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => {
      cancelAnimationFrame(raf);
      last.current = null;
    };
  }, [playing, speed, range]);

  const focus: ViewFocus | null = useMemo(() => {
    const first = valid[0];
    if (!first) return null;
    const at = samplePose(first, Math.min(Math.max(0, first.frames[0].t), first.frames[first.frames.length - 1].t));
    const pelvis = at?.joints[JOINT_INDEX.pelvis];
    return pelvis ? { target: [pelvis[0], pelvis[1], 1.0], radius: 1.25 } : null;
  }, [valid]);

  const panels = useMemo(
    () => (mode === "overlay" ? [{ key: "all", sequences: valid }] : valid.map((s) => ({ key: s.id, sequences: [s] }))),
    [mode, valid],
  );
  const layout: PanelLayout | null = panels.length > 1 ? { cols: panels.length, rows: 1, gapPx: 6 } : null;
  const shownGhosts = ghosts ? ghostTimes : [];
  const backWidth = useMemo(() => backViewWidth(valid), [valid]);

  if (!range) {
    return <p className="rounded-xl border px-3 py-6 text-center text-sm text-muted-foreground">表示できる姿勢がありません。</p>;
  }

  return (
    <div className="flex flex-col gap-3">
      <div className="flex flex-wrap items-center gap-2">
        {valid.length > 1 && (
          <Segmented
            label="並べ方"
            value={mode}
            options={[
              { id: "panels", label: "並べる" },
              { id: "overlay", label: "重ねる" },
            ]}
            onChange={setMode}
          />
        )}
        <Segmented
          label="打点の残像"
          value={ghosts ? "on" : "off"}
          options={[
            { id: "on", label: "打点の残像あり" },
            { id: "off", label: "なし" },
          ]}
          onChange={(v) => setGhosts(v === "on")}
        />
      </div>
      <div className="flex flex-wrap gap-x-3 gap-y-1">
        {valid.map((s) => {
          const pose = samplePose(s, time);
          const count = s.frames[0].joints.length;
          return (
            <LegendChip
              key={s.id}
              color={s.color}
              label={s.label}
              count={pose ? pose.present : 0}
              unit={pose ? `/${count}関節` : "（この時刻の姿勢なし）"}
            />
          );
        })}
      </div>
      <VizFrame
        label={title}
        initialView={initialView}
        focus={focus}
        height={height}
        showPerf={showPerf}
        layoutKey={mode}
        overlay={
          layout ? (
            <div className="pointer-events-none absolute inset-0 grid" style={{ gap: 6, gridTemplateColumns: `repeat(${panels.length}, minmax(0, 1fr))` }}>
              {panels.map((p) => (
                <div key={p.key} className="relative rounded-lg ring-1 ring-white/10">
                  <span className="absolute top-1.5 left-2 rounded-md bg-black/50 px-2 py-0.5 text-[11px] font-medium" style={{ color: STAGE.ink }}>
                    {p.sequences[0]?.label}
                  </span>
                </div>
              ))}
            </div>
          ) : null
        }
        fallbackName="後ろから見た図"
        fallback={
          mode === "panels" ? (
            <div className="grid gap-1.5" style={{ gridTemplateColumns: `repeat(${valid.length}, minmax(0, 1fr))` }}>
              {valid.map((s) => (
                <figure key={s.id} className="flex flex-col gap-1">
                  <figcaption className="text-xs font-medium">{s.label}</figcaption>
                  <PoseBackView sequences={[s]} time={time} title={`${s.label}（後ろから見た図）`} widthM={backWidth} />
                </figure>
              ))}
            </div>
          ) : (
            <PoseBackView sequences={valid} time={time} title={`${title}（後ろから見た図）`} widthM={backWidth} />
          )
        }
      >
        {(frame) => <PoseScene frame={frame} panels={panels} layout={layout} time={time} ghostTimes={shownGhosts} />}
      </VizFrame>
      <div className="flex flex-wrap items-center gap-3">
        <button
          type="button"
          onClick={() => setPlaying((p) => !p)}
          className="inline-flex min-h-9 items-center gap-1.5 rounded-lg border px-3 text-xs font-medium hover:bg-accent"
          aria-pressed={playing}
        >
          {playing ? <Pause className="size-4" aria-hidden /> : <Play className="size-4" aria-hidden />}
          {playing ? "止める" : "再生"}
        </button>
        <Segmented label="再生の速さ" value={speed} options={SPEEDS} onChange={setSpeed} />
        <label className="flex min-w-56 flex-1 items-center gap-2 text-xs">
          <span className="shrink-0 text-muted-foreground">時刻</span>
          <input
            type="range"
            min={range.start}
            max={range.end}
            step={1 / 30}
            value={time}
            onChange={(e) => {
              setPlaying(false);
              setTime(Number(e.target.value));
            }}
            className="w-full accent-[color:var(--primary)]"
            aria-valuetext={`打点から${time >= 0 ? "+" : ""}${time.toFixed(2)}秒`}
          />
          <span className="w-20 shrink-0 text-right tabular-nums">
            {time >= 0 ? "+" : ""}
            {time.toFixed(2)} 秒
          </span>
        </label>
      </div>
      <p className="text-xs text-muted-foreground">
        時刻は打点を0秒とした秒数です。体は関節の骨格（SMPLの関節）だけで描き、取れなかった関節とその骨は描きません。左半身は少し暗い色です。
        {reducedMotion && "「視差効果を減らす」が有効なため、自動では動かしません。"}
      </p>
      {invalid.length > 0 && (
        <p className="text-xs text-muted-foreground" data-testid="pose-invalid">
          描かない姿勢 {invalid.length}件（{invalid.map((i) => `${i.label}: ${POSE_PROBLEM_LABEL[i.problem]}`).join("・")}）
        </p>
      )}
    </div>
  );
}
