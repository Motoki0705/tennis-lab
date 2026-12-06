"use client";

import { Hand, Move3d, RotateCcw } from "lucide-react";
import { Component, type ReactNode, useCallback, useEffect, useMemo, useRef, useState } from "react";

import { cn } from "@/lib/utils";
import type { BenchmarkSummary } from "@/lib/viz3d/perf";
import { type GroundRect, STAGE_GROUND } from "@/lib/viz3d/coords";
import { STAGE } from "@/lib/viz3d/palette";
import {
  fallbackMessage,
  type FallbackReason,
  type FrameState,
  type RenderStats,
  VIEW_PRESETS,
  type ViewFocus,
  type ViewPreset,
} from "@/lib/viz3d/view";

import { Segmented } from "@/components/controls/segmented";
import { useCoarsePointer, useReducedMotion } from "./use-media";

/** True when the browser can create a WebGL context. The probe context is released at once. */
export function detectWebGL(): boolean {
  try {
    const canvas = document.createElement("canvas");
    const gl = canvas.getContext("webgl2") ?? canvas.getContext("webgl");
    if (!gl) return false;
    gl.getExtension("WEBGL_lose_context")?.loseContext();
    return true;
  } catch {
    return false;
  }
}

class SceneBoundary extends Component<{ onError: (reason: FallbackReason) => void; children: ReactNode }, { failed: boolean }> {
  state = { failed: false };

  static getDerivedStateFromError() {
    return { failed: true };
  }

  componentDidCatch(error: unknown) {
    console.error("The 3D view could not start; showing the 2D view instead.", error);
    this.props.onError(String(error).includes("WebGL") ? "no_webgl" : "load_failed");
  }

  render() {
    return this.state.failed ? null : this.props.children;
  }
}

export interface VizFrameProps {
  /** Accessible name of the 3D view. */
  label: string;
  /** The 2D stand-in shown when 3D cannot run. Required: a view never shows an empty box. */
  fallback: ReactNode;
  /** What the stand-in shows, for the message. */
  fallbackName?: string;
  /** Renders the lazily loaded scene. */
  children: (frame: FrameState) => ReactNode;
  initialView?: ViewPreset;
  focus?: ViewFocus | null;
  /**
   * The ground drawn under the scene (default: the stage). A display passes
   * its `CourtFrame.ground`, the same as its 2D stand-in's.
   */
  ground?: GroundRect;
  /** CSS height of the canvas. */
  height?: string;
  /** Labels drawn over the canvas (e.g. panel titles). */
  overlay?: ReactNode;
  /** Changing it re-applies the current preset (e.g. after switching the panel layout). */
  layoutKey?: string;
  /** Show the frame-rate readout and the measurement button (development pages). */
  showPerf?: boolean;
}

type Phase = "checking" | "loading" | "ready" | FallbackReason;

/**
 * The frame around every 3D view: it checks WebGL, loads the scene lazily,
 * pauses drawing off screen, follows "reduce motion", keeps page scrolling on
 * touch screens until orbiting is switched on, and falls back to the 2D view
 * with a visible message when 3D cannot run.
 */
export function VizFrame({
  label,
  fallback,
  fallbackName = "上から見た図",
  children,
  initialView = "behind_a",
  focus = null,
  ground = STAGE_GROUND,
  height = "clamp(320px, 60vh, 600px)",
  overlay,
  layoutKey,
  showPerf = false,
}: VizFrameProps) {
  const reducedMotion = useReducedMotion();
  const coarsePointer = useCoarsePointer();
  const [host, setHost] = useState<HTMLDivElement | null>(null);
  const mountedAt = useRef(0);
  const [phase, setPhase] = useState<Phase>("checking");
  const [attempt, setAttempt] = useState(0);
  const checkedAttempt = useRef<number | null>(null);
  const [view, setView] = useState<ViewPreset>(initialView);
  const [viewNonce, setViewNonce] = useState(0);
  const [touchOrbit, setTouchOrbit] = useState(false);
  const [wheelZoom, setWheelZoom] = useState(false);
  const [visible, setVisible] = useState(false);
  const [stats, setStats] = useState<RenderStats | null>(null);
  const [firstFrameMs, setFirstFrameMs] = useState<number | null>(null);
  const [benchmarkNonce, setBenchmarkNonce] = useState(0);
  const [bench, setBench] = useState<BenchmarkSummary | null | "running">(null);

  useEffect(() => {
    // Cache Components can restart effects when a visited tab is shown again.
    if (checkedAttempt.current === attempt) return;
    checkedAttempt.current = attempt;
    mountedAt.current = performance.now();
    // The check reads the browser, so it runs after mounting; the server render shows "checking".
    setPhase(detectWebGL() ? "loading" : "no_webgl");
  }, [attempt]);

  // The host is replaced after a retry, so observe whichever element is mounted.
  useEffect(() => {
    if (!host) return;
    const observer = new IntersectionObserver(([entry]) => setVisible(entry.isIntersecting), { rootMargin: "120px" });
    observer.observe(host);
    return () => observer.disconnect();
  }, [host]);

  // Re-apply the preset after a layout switch so the court fits the new panels.
  const firstLayout = useRef(layoutKey);
  useEffect(() => {
    if (firstLayout.current === layoutKey) return;
    firstLayout.current = layoutKey;
    setViewNonce((n) => n + 1);
  }, [layoutKey]);

  const onReady = useCallback(() => {
    setPhase((p) => (p === "loading" ? "ready" : p));
    setFirstFrameMs((v) => v ?? Math.round(performance.now() - mountedAt.current));
  }, []);
  const onContextLost = useCallback(() => setPhase("context_lost"), []);
  const onError = useCallback((reason: FallbackReason) => setPhase(reason), []);
  const onBenchmark = useCallback((summary: BenchmarkSummary | null) => setBench(summary), []);

  const interactive = !coarsePointer || touchOrbit;
  const frame: FrameState = useMemo(
    () => ({
      view,
      viewNonce,
      focus,
      ground,
      interactive,
      wheelZoom,
      reducedMotion,
      visible,
      coarsePointer,
      benchmarkNonce,
      onReady,
      onContextLost,
      onStats: setStats,
      onBenchmark,
    }),
    [view, viewNonce, focus, ground, interactive, wheelZoom, reducedMotion, visible, coarsePointer, benchmarkNonce, onReady, onContextLost, onBenchmark],
  );

  const failed = phase === "no_webgl" || phase === "context_lost" || phase === "load_failed";
  const sceneMounted = phase === "loading" || phase === "ready";

  return (
    <section
      aria-label={label}
      className="flex flex-col gap-2"
      data-testid="viz-frame"
      data-viz-phase={phase}
      data-first-frame-ms={firstFrameMs ?? undefined}
      data-draw-calls={stats?.calls}
      data-triangles={stats?.triangles}
      data-bench={bench && bench !== "running" ? JSON.stringify(bench) : undefined}
    >
      {failed ? (
        <div className="flex flex-col gap-2" data-testid="viz-fallback">
          <p role="status" className="flex flex-wrap items-center gap-2 rounded-lg border bg-muted px-3 py-2 text-sm">
            <span>{fallbackMessage(phase, fallbackName)}</span>
            {phase !== "no_webgl" && (
              <button
                type="button"
                className="inline-flex items-center gap-1 rounded-md border bg-background px-2 py-1 text-xs font-medium hover:bg-accent"
                onClick={() => setAttempt((a) => a + 1)}
              >
                <RotateCcw className="size-3.5" aria-hidden />
                3Dをもう一度試す
              </button>
            )}
          </p>
          {fallback}
        </div>
      ) : (
        <>
          <div className="flex flex-wrap items-center justify-between gap-2">
            <Segmented
              compact
              label="視点"
              value={view}
              options={VIEW_PRESETS.map((p) => [p.id, p.label] as const)}
              onChange={(id) => {
                setView(id);
                setViewNonce((n) => n + 1);
              }}
            />
            {coarsePointer && (
              <button
                type="button"
                aria-pressed={touchOrbit}
                onClick={() => setTouchOrbit((v) => !v)}
                className={cn(
                  "inline-flex min-h-10 items-center gap-1.5 rounded-lg border px-3 text-xs font-medium",
                  touchOrbit ? "border-primary bg-primary text-primary-foreground" : "bg-background",
                )}
              >
                {touchOrbit ? <Hand className="size-4" aria-hidden /> : <Move3d className="size-4" aria-hidden />}
                {touchOrbit ? "操作を終える" : "3Dを動かす"}
              </button>
            )}
          </div>
          <div
            ref={setHost}
            className={cn(
              "relative isolate overflow-hidden rounded-xl ring-1 ring-black/5",
              coarsePointer && touchOrbit && "ring-2 ring-primary",
            )}
            style={{ height, background: `linear-gradient(180deg, ${STAGE.backgroundTop}, ${STAGE.backgroundBottom})` }}
            data-testid="viz-canvas-host"
            onPointerDown={() => setWheelZoom(true)}
            onPointerLeave={() => setWheelZoom(false)}
          >
            {sceneMounted && (
              <SceneBoundary key={attempt} onError={onError}>
                {children(frame)}
              </SceneBoundary>
            )}
            {overlay}
            {phase !== "ready" && (
              <div className="pointer-events-none absolute inset-0 grid place-items-center text-sm" style={{ color: STAGE.inkSecondary }}>
                <span className="animate-pulse motion-reduce:animate-none">3Dを準備しています…</span>
              </div>
            )}
          </div>
          <p className="text-[11px] text-muted-foreground">
            {coarsePointer
              ? touchOrbit
                ? "1本指で回転・2本指で拡大と移動。終わったら「操作を終える」でページのスクロールに戻ります。"
                : "「3Dを動かす」で回転・拡大できます。視点のボタンはいつでも使えます。"
              : wheelZoom
                ? "ドラッグで回転・右ドラッグで移動・ホイールで拡大"
                : "ドラッグで回転・右ドラッグで移動・図をクリックするとホイールで拡大"}
          </p>
        </>
      )}
      {showPerf && !failed && (
        <PerfReadout
          firstFrameMs={firstFrameMs}
          stats={stats}
          bench={bench}
          disabled={phase !== "ready" || bench === "running"}
          onMeasure={() => {
            setBench("running");
            setBenchmarkNonce((n) => n + 1);
          }}
        />
      )}
    </section>
  );
}

function PerfReadout({
  firstFrameMs,
  stats,
  bench,
  disabled,
  onMeasure,
}: {
  firstFrameMs: number | null;
  stats: RenderStats | null;
  bench: BenchmarkSummary | null | "running";
  disabled: boolean;
  onMeasure: () => void;
}) {
  return (
    <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-xs text-muted-foreground tabular-nums" data-testid="viz-perf">
      <span>初回描画 {firstFrameMs === null ? "—" : `${firstFrameMs} ms`}</span>
      <span>描画呼び出し {stats ? stats.calls : "—"}</span>
      <span>三角形 {stats ? stats.triangles.toLocaleString() : "—"}</span>
      <span>
        回転中{" "}
        {bench === "running"
          ? "計測中…"
          : bench
            ? `${bench.fps.toFixed(0)} fps（中央 ${bench.p50Ms.toFixed(1)} ms・95% ${bench.p95Ms.toFixed(1)} ms${bench.pauses > 0 ? `・描画が止まった${bench.pauses}回の間を除く` : ""}）`
            : "—"}
      </span>
      <button type="button" className="rounded-md border px-2 py-1 font-medium text-foreground hover:bg-accent disabled:opacity-50" disabled={disabled} onClick={onMeasure}>
        4秒回して計測
      </button>
    </div>
  );
}
