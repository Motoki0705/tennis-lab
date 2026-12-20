"use client";

import { Pause, Play } from "lucide-react";
import dynamic from "next/dynamic";
import { useEffect, useMemo, useRef, useState } from "react";

import { cn } from "@/lib/utils";
import { backViewFrame } from "@/lib/viz3d/back-view";
import { countByReason } from "@/lib/viz3d/missing";
import { posePanelLayout } from "@/lib/viz3d/panels";
import { STAGE } from "@/lib/viz3d/palette";
import {
  MAX_GHOST_TIMES,
  MAX_POSE_SEQUENCES,
  nearestStep,
  playbackClock,
  PLAYBACK_SPEEDS,
  type PlaybackSpeed,
  type PoseArrangement,
  poseLayout,
  POSE_PROBLEM_LABEL,
  poseProblem,
  type PoseSequence,
  poseTimeline,
  samplePose,
  SKELETONS,
  type SkeletonKind,
  stepDurations,
} from "@/lib/viz3d/skeleton";
import type { ViewPreset } from "@/lib/viz3d/view";

import { Segmented } from "@/components/controls/segmented";

import { CoverageNote, LegendChip } from "./controls";
import { PoseBackView } from "./fallback/top-views";
import { useReducedMotion, useWideScreen } from "./use-media";
import { VizFrame } from "./viz-frame";

const PoseScene = dynamic(() => import("./scenes/pose-scene"), { ssr: false });

const SPEED_LABEL: Record<PlaybackSpeed, string> = { 0.25: "1/4", 0.5: "1/2", 1: "等速" };
const SPEEDS: readonly (readonly [`${PlaybackSpeed}`, string])[] = PLAYBACK_SPEEDS.map((speed) => [String(speed) as `${PlaybackSpeed}`, SPEED_LABEL[speed]]);

const SKELETON_LABEL: Record<SkeletonKind, string> = { coco17: "COCO17", smpl22: "SMPL 22", smpl24: "SMPL 24" };

export interface PoseViewProps {
  title: string;
  /** Sequences to compare (up to `MAX_POSE_SEQUENCES` are drawn; the rest are counted). Times are seconds from the contact. */
  sequences: readonly PoseSequence[];
  /** Times drawn as faint stick figures (e.g. the contact); up to `MAX_GHOST_TIMES`. */
  ghostTimes?: readonly number[];
  initialView?: ViewPreset;
  height?: string;
  showPerf?: boolean;
  /**
   * `lab` (default) has every control and note. `player` is the match page's:
   * overlaid only, slowed playback, the time as before/after the contact, and
   * no skeleton names, joint counts or backend notes.
   */
  variant?: "lab" | "player";
}

/**
 * Body pose as a joint skeleton (no mesh) with a time slider. Side by side,
 * each panel's camera follows its own player (turned for the other end);
 * overlaid, the others are moved onto the first player's hips and court end.
 */
export function PoseView({ title, sequences, ghostTimes = [0], initialView = "side", height, showPerf, variant = "lab" }: PoseViewProps) {
  const player = variant === "player";
  const reducedMotion = useReducedMotion();
  const wide = useWideScreen();
  const valid = useMemo(() => sequences.filter((s) => poseProblem(s) === null), [sequences]);
  const invalid = useMemo(
    () =>
      sequences.flatMap((s) => {
        const problem = poseProblem(s);
        return problem ? [{ id: s.id, label: s.label, problem }] : [];
      }),
    [sequences],
  );
  const shown = useMemo(() => valid.slice(0, MAX_POSE_SEQUENCES), [valid]);
  const ghostsShown = ghostTimes.slice(0, MAX_GHOST_TIMES);
  // The slider steps through real frames (`poseTimeline`); the time is the step's, read by each sequence as its own frame.
  const timeline = useMemo(() => poseTimeline(shown), [shown]);
  const [step, setStep] = useState(() => (timeline.length > 0 ? nearestStep(timeline, 0) : 0));
  // A caller's new, shorter set of sequences keeps the step within its timeline.
  const at = Math.min(step, Math.max(0, timeline.length - 1));
  const time = timeline.length > 0 ? timeline[at] : 0;
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState<(typeof SPEEDS)[number][0]>("0.25");
  // Side by side reads more clearly at first; overlaying shows timing differences on request.
  const [mode, setMode] = useState<PoseArrangement>("panels");
  const [ghosts, setGhosts] = useState(true);

  // Playback steps frame by frame at the chosen speed (each frame held for its time, the last as long as the others,
  // like slowed video; `playbackClock`), looping; it only starts on the user's request, never by itself.
  const stepRef = useRef(at);
  useEffect(() => {
    stepRef.current = at;
  }, [at]);
  const durations = useMemo(() => stepDurations(timeline, shown), [timeline, shown]);
  useEffect(() => {
    if (!playing || durations.length === 0) return;
    const clock = playbackClock(durations, stepRef.current, Number(speed));
    let raf = 0;
    const tick = (now: number) => {
      setStep(clock(now));
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [playing, speed, durations]);

  const arrangement = shown.length > 1 && !player ? mode : "overlay";
  const layout = useMemo(() => (shown.length > 0 ? poseLayout(shown, arrangement) : null), [shown, arrangement]);
  const panelCount = layout?.panels.length ?? 0;
  const panelLayout = posePanelLayout(panelCount, wide);
  const cols = panelLayout?.cols ?? 1;
  const backFrame = useMemo(() => backViewFrame(shown), [shown]);
  const shownGhosts = ghosts && !player ? ghostsShown : [];

  if (timeline.length === 0 || !layout) {
    return (
      <div className="flex flex-col gap-2">
        <p className="rounded-xl border px-3 py-6 text-center text-sm text-muted-foreground">表示できる姿勢がありません。</p>
        {!player && <InvalidNote invalid={invalid} />}
      </div>
    );
  }

  return (
    <div className="flex flex-col gap-3">
      {!player && <div className="flex flex-wrap items-center gap-2">
        {shown.length > 1 && (
          <Segmented
            compact
            label="並べ方"
            value={mode}
            options={[
              ["panels", "並べる"],
              ["overlay", "重ねる（腰と向きをそろえる）"],
            ]}
            onChange={setMode}
          />
        )}
        <Segmented
          compact
          label="打点の残像"
          value={ghosts ? "on" : "off"}
          options={[
            ["on", ghostTimes.length > ghostsShown.length ? `残像あり（${ghostsShown.length}／${ghostTimes.length}時刻）` : "打点の残像あり"],
            ["off", "なし"],
          ]}
          onChange={(v) => setGhosts(v === "on")}
        />
      </div>}
      <div className="flex flex-wrap gap-x-3 gap-y-1">
        {player && shown.map((s) => <LegendChip key={s.id} color={s.color} label={s.label} />)}
        {!player && shown.map((s) => {
          const pose = samplePose(s, time);
          const count = SKELETONS[s.skeleton].joints.length;
          return (
            <LegendChip
              key={s.id}
              color={s.color}
              label={`${s.label}（${SKELETON_LABEL[s.skeleton]}）`}
              count={pose ? pose.present : 0}
              unit={pose ? `/${count}関節` : "（この時刻の姿勢なし）"}
            />
          );
        })}
      </div>
      <VizFrame
        label={title}
        initialView={initialView}
        focus={layout.focus}
        ground={layout.ground}
        height={height}
        showPerf={showPerf}
        layoutKey={`${arrangement}-${panelLayout?.cols ?? 1}`}
        overlay={
          panelLayout ? (
            <div
              className="pointer-events-none absolute inset-0 grid"
              style={{ gap: panelLayout.gapPx, gridTemplateColumns: `repeat(${panelLayout.cols}, minmax(0, 1fr))`, gridTemplateRows: `repeat(${panelLayout.rows}, minmax(0, 1fr))` }}
              data-testid="pose-panel-labels"
            >
              {layout.panels.map((p) => (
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
          arrangement === "panels" ? (
            <div className="grid gap-1.5" style={{ gridTemplateColumns: `repeat(${cols}, minmax(0, 1fr))` }}>
              {layout.panels.map((p) => (
                <figure key={p.key} className="flex flex-col gap-1">
                  <figcaption className="text-xs font-medium">{p.sequences[0].label}</figcaption>
                  <PoseBackView
                    sequences={p.sequences}
                    behind={p.sequences[0].side}
                    time={time}
                    ghostTimes={shownGhosts}
                    title={`${p.sequences[0].label}（後ろから見た図）`}
                    frame={backFrame}
                  />
                </figure>
              ))}
            </div>
          ) : (
            <PoseBackView
              sequences={layout.panels[0].sequences}
              behind={shown[0].side}
              time={time}
              ghostTimes={shownGhosts}
              title={`${title}（後ろから見た図）`}
              frame={backFrame}
            />
          )
        }
      >
        {(frame) => <PoseScene frame={frame} panels={layout.panels} layout={panelLayout} time={time} ghostTimes={shownGhosts} />}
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
        {!player && <Segmented compact label="再生の速さ" value={speed} options={SPEEDS} onChange={setSpeed} />}
        {player && (
          <button
            type="button"
            onClick={() => {
              setPlaying(false);
              setStep(nearestStep(timeline, 0));
            }}
            className="inline-flex min-h-9 items-center rounded-lg border px-3 text-xs font-medium hover:bg-accent"
          >
            打点へ
          </button>
        )}
        <div className="flex min-w-56 flex-1 flex-col gap-1">
          <label className="flex items-center gap-2 text-xs">
            <span className="shrink-0 text-muted-foreground">時刻</span>
            <input
              type="range"
              min={0}
              max={timeline.length - 1}
              step={1}
              value={at}
              onChange={(e) => {
                setPlaying(false);
                setStep(Number(e.target.value));
              }}
              className="w-full accent-[color:var(--primary)]"
              aria-valuetext={player ? contactRelative(time) : `打点から${signedSeconds(time)}秒（${at + 1}／${timeline.length}フレーム）`}
            />
            <span className={cn("shrink-0 text-right tabular-nums", player ? "w-28" : "w-24")} data-testid="pose-time">
              {player ? contactRelative(time) : `${signedSeconds(time)} 秒`}
            </span>
          </label>
          {player ? <ContactMark timeline={timeline} /> : <ContactWindows sequences={shown} timeline={timeline} />}
        </div>
      </div>
      {!player && (
        <>
          <CoverageNote
            drawn={shown.length}
            unit="本"
            invalid={countByReason(invalid.map((i) => POSE_PROBLEM_LABEL[i.problem]))}
            overLimit={valid.length - shown.length}
          />
          <InvalidNote invalid={invalid} />
          <QualityNotes sequences={shown} />
        </>
      )}
      {player && invalid.length > 0 && <p className="text-xs text-muted-foreground">姿勢を描けない打球が{invalid.length}本あります。</p>}
      <p className="text-xs text-muted-foreground">
        {player
          ? "打点で腰の位置と向きをそろえて重ねています。体は関節の骨格だけで描き、取れなかった関節は描きません。左半身は少し暗い色です。"
          : "時刻は打点を0秒とした秒数です。体は関節の骨格だけで描き、取れなかった関節とその骨は描きません。左半身は少し暗い色です。"}
        {reducedMotion && "「視差効果を減らす」が有効なため、自動では動かしません。"}
      </p>
    </div>
  );
}

/** The time as players say it: before or after the contact, to the hundredth of a second. */
export function contactRelative(t: number): string {
  const seconds = Math.abs(t).toFixed(2);
  if (seconds === "0.00") return "打点";
  return t < 0 ? `打点の${seconds}秒前` : `打点の${seconds}秒後`;
}

/** The contact's place under the time slider, at the slider's step nearest 0 s. */
function ContactMark({ timeline }: { timeline: readonly number[] }) {
  const along = (nearestStep(timeline, 0) / Math.max(1, timeline.length - 1)) * 100;
  return (
    <div className="relative h-4 pl-9 pr-30 text-[10px] leading-4 text-muted-foreground" data-testid="contact-mark">
      <div className="relative h-full">
        <span className="absolute top-0 flex -translate-x-1/2 flex-col items-center" style={{ left: `${along}%` }}>
          <span aria-hidden className="h-1.5 w-0.5 bg-foreground" />
          打点
        </span>
      </div>
    </div>
  );
}

/** Seconds from the contact to the millisecond (frames of 60 fps and more stay apart), signed. */
function signedSeconds(t: number): string {
  return `${t >= 0 ? "+" : ""}${t.toFixed(3)}`;
}

/**
 * Each sequence's contact window as a bar under the time slider, at the
 * slider's steps nearest to its ends (the slider steps by frame, not by
 * second); "なし" when the backend gives none.
 */
function ContactWindows({ sequences, timeline }: { sequences: readonly PoseSequence[]; timeline: readonly number[] }) {
  const along = (t: number) => (nearestStep(timeline, t) / Math.max(1, timeline.length - 1)) * 100;
  return (
    <div className="flex flex-col gap-0.5 pl-9 pr-26" data-testid="contact-windows">
      {sequences.map((s) => {
        const w = s.contactWindow;
        return (
          <div key={s.id} className="relative h-3 text-[10px] leading-3 text-muted-foreground" title={`${s.label}の打点の幅`}>
            {w ? (
              <span
                className="absolute top-0.5 h-2 rounded-sm"
                style={{
                  left: `${along(w.start)}%`,
                  width: `max(3px, ${along(w.end) - along(w.start)}%)`,
                  background: s.color,
                }}
                aria-label={`${s.label}の打点の幅 ${w.start.toFixed(3)}〜${w.end.toFixed(3)}秒`}
              />
            ) : (
              <span>{s.label}: 打点の幅なし</span>
            )}
          </div>
        );
      })}
    </div>
  );
}

function InvalidNote({ invalid }: { invalid: readonly { id: string; label: string; problem: keyof typeof POSE_PROBLEM_LABEL }[] }) {
  if (invalid.length === 0) return null;
  return (
    <p className="text-xs text-muted-foreground" data-testid="pose-invalid">
      描かない姿勢 {invalid.length}件（{invalid.map((i) => `${i.label}: ${POSE_PROBLEM_LABEL[i.problem]}`).join("・")}）
    </p>
  );
}

/** The backend's reasons for withheld joints or values, as given. */
function QualityNotes({ sequences }: { sequences: readonly PoseSequence[] }) {
  const withNotes = sequences.filter((s) => s.qualityNotes.length > 0);
  if (withNotes.length === 0) return null;
  return (
    <ul className="flex flex-col gap-0.5 text-xs text-muted-foreground" data-testid="pose-quality-notes">
      {withNotes.map((s) => (
        <li key={s.id}>
          {s.label}: {s.qualityNotes.join("・")}
        </li>
      ))}
    </ul>
  );
}
