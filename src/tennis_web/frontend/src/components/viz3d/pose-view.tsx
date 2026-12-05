"use client";

import { Pause, Play } from "lucide-react";
import dynamic from "next/dynamic";
import { useEffect, useMemo, useRef, useState } from "react";

import { backViewFrame } from "@/lib/viz3d/back-view";
import { countByReason } from "@/lib/viz3d/missing";
import type { PanelLayout } from "@/lib/viz3d/panels";
import { STAGE } from "@/lib/viz3d/palette";
import {
  MAX_GHOST_TIMES,
  MAX_POSE_SEQUENCES,
  type PoseArrangement,
  poseLayout,
  POSE_PROBLEM_LABEL,
  poseProblem,
  type PoseSequence,
  samplePose,
  SKELETONS,
  type SkeletonKind,
  timeRange,
} from "@/lib/viz3d/skeleton";
import type { ViewPreset } from "@/lib/viz3d/view";

import { CoverageNote, LegendChip, Segmented } from "./controls";
import { PoseBackView } from "./fallback/top-views";
import { useReducedMotion, useWideScreen } from "./use-media";
import { VizFrame } from "./viz-frame";

const PoseScene = dynamic(() => import("./scenes/pose-scene"), { ssr: false });

const SPEEDS = [
  { id: "0.25", label: "1/4" },
  { id: "0.5", label: "1/2" },
  { id: "1", label: "等速" },
] as const;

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
}

/**
 * Body pose as a joint skeleton (no mesh) with a time slider. Side by side,
 * each panel's camera follows its own player (turned for the other end);
 * overlaid, the others are moved onto the first player's hips and court end.
 */
export function PoseView({ title, sequences, ghostTimes = [0], initialView = "side", height, showPerf }: PoseViewProps) {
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
  const range = useMemo(() => timeRange(shown), [shown]);
  // One frame of the finest sequence per slider step.
  const frameStep = shown.length > 0 ? 1 / Math.max(...shown.map((s) => s.fps)) : 1;
  const [time, setTime] = useState(() => (range ? Math.min(Math.max(0, range.start), range.end) : 0));
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState<(typeof SPEEDS)[number]["id"]>("0.25");
  // Side by side reads more clearly at first; overlaying shows timing differences on request.
  const [mode, setMode] = useState<PoseArrangement>("panels");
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

  const arrangement = shown.length > 1 ? mode : "overlay";
  const layout = useMemo(() => (shown.length > 0 ? poseLayout(shown, arrangement) : null), [shown, arrangement]);
  const panelCount = layout?.panels.length ?? 0;
  const cols = panelCount <= 2 || wide ? panelCount : 2;
  const panelLayout: PanelLayout | null = panelCount > 1 ? { cols, rows: Math.ceil(panelCount / cols), gapPx: 6 } : null;
  const backFrame = useMemo(() => backViewFrame(shown), [shown]);
  const shownGhosts = ghosts ? ghostsShown : [];

  if (!range || !layout) {
    return (
      <div className="flex flex-col gap-2">
        <p className="rounded-xl border px-3 py-6 text-center text-sm text-muted-foreground">表示できる姿勢がありません。</p>
        <InvalidNote invalid={invalid} />
      </div>
    );
  }

  return (
    <div className="flex flex-col gap-3">
      <div className="flex flex-wrap items-center gap-2">
        {shown.length > 1 && (
          <Segmented
            label="並べ方"
            value={mode}
            options={[
              { id: "panels", label: "並べる" },
              { id: "overlay", label: "重ねる（腰と向きをそろえる）" },
            ]}
            onChange={setMode}
          />
        )}
        <Segmented
          label="打点の残像"
          value={ghosts ? "on" : "off"}
          options={[
            { id: "on", label: ghostTimes.length > ghostsShown.length ? `残像あり（${ghostsShown.length}／${ghostTimes.length}時刻）` : "打点の残像あり" },
            { id: "off", label: "なし" },
          ]}
          onChange={(v) => setGhosts(v === "on")}
        />
      </div>
      <div className="flex flex-wrap gap-x-3 gap-y-1">
        {shown.map((s) => {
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
        height={height}
        showPerf={showPerf}
        layoutKey={`${arrangement}-${panelLayout?.cols ?? 1}`}
        overlay={
          panelLayout ? (
            <div
              className="pointer-events-none absolute inset-0 grid"
              style={{ gap: 6, gridTemplateColumns: `repeat(${panelLayout.cols}, minmax(0, 1fr))`, gridTemplateRows: `repeat(${panelLayout.rows}, minmax(0, 1fr))` }}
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
        <Segmented label="再生の速さ" value={speed} options={SPEEDS} onChange={setSpeed} />
        <div className="flex min-w-56 flex-1 flex-col gap-1">
          <label className="flex items-center gap-2 text-xs">
            <span className="shrink-0 text-muted-foreground">時刻</span>
            <input
              type="range"
              min={range.start}
              max={range.end}
              step={frameStep}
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
          <ContactWindows sequences={shown} range={range} />
        </div>
      </div>
      <CoverageNote
        drawn={shown.length}
        unit="本"
        invalid={countByReason(invalid.map((i) => POSE_PROBLEM_LABEL[i.problem]))}
        overLimit={valid.length - shown.length}
      />
      <InvalidNote invalid={invalid} />
      <QualityNotes sequences={shown} />
      <p className="text-xs text-muted-foreground">
        時刻は打点を0秒とした秒数です。体は関節の骨格だけで描き、取れなかった関節とその骨は描きません。左半身は少し暗い色です。
        {reducedMotion && "「視差効果を減らす」が有効なため、自動では動かしません。"}
      </p>
    </div>
  );
}

/** Each sequence's contact window as a bar under the time slider; "なし" when the backend gives none. */
function ContactWindows({ sequences, range }: { sequences: readonly PoseSequence[]; range: { start: number; end: number } }) {
  const span = range.end - range.start || 1;
  return (
    <div className="flex flex-col gap-0.5 pl-9 pr-22" data-testid="contact-windows">
      {sequences.map((s) => {
        const w = s.contactWindow;
        return (
          <div key={s.id} className="relative h-3 text-[10px] leading-3 text-muted-foreground" title={`${s.label}の打点の幅`}>
            {w ? (
              <span
                className="absolute top-0.5 h-2 rounded-sm"
                style={{
                  left: `${((Math.max(w.start, range.start) - range.start) / span) * 100}%`,
                  width: `max(3px, ${((Math.min(w.end, range.end) - Math.max(w.start, range.start)) / span) * 100}%)`,
                  background: s.color,
                }}
                aria-label={`${s.label}の打点の幅 ${w.start.toFixed(2)}〜${w.end.toFixed(2)}秒`}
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
