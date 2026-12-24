"use client";

import { ArrowLeft, Loader2, Maximize2, Minimize2, Play, RotateCcw, Undo2 } from "lucide-react";
import dynamic from "next/dynamic";
import { Component, type ReactNode, useCallback, useEffect, useMemo, useRef, useState } from "react";

import { formValue } from "@/lib/analysis/form";
import type { AnalysisPage, PointView } from "@/lib/analysis/page-model";
import type { PlayerCard } from "@/lib/analysis/players";
import { type Insets, rallyBox, standingView, type ViewId } from "@/lib/stage/camera";
import { PlaybackClock } from "@/lib/stage/clock";
import { type FormLayout, type FormScene, formView, type FormViewId } from "@/lib/stage/form-scene";
import { PAIR_COLOR } from "@/lib/stage/palette";
import { replayRange, SHOT_LEAD_SEC } from "@/lib/stage/replay";
import type { SceneShot, ShotScene } from "@/lib/stage/scene";
import { cn } from "@/lib/utils";

import { LabelBoard } from "./labels";
import { ReplayControls } from "./replay-controls";
import { FlatCourt, FlatForm } from "./stage-flat";
import { Caption, FormLabels, GLASS, PlayerTags, SetLegend, ToneLegend, type ViewOption, ViewSwitch, ZoneLabels } from "./stage-parts";
import { SwingControls } from "./swing-controls";
import type { Shot } from "./three/stage-canvas";
import { useCoarsePointer, useReducedMotion } from "./use-media";
import { type MotionProblem, type MotionState, usePointClip } from "./use-motion";
import { useSettled } from "./use-settled";
import { useSwing } from "./use-swing";

const StageWorld = dynamic(() => import("./three/stage-world"), { ssr: false });

/** What the page puts on the stage: the shots of a section, one point played back, or two swings of a stroke. */
export type StageContent =
  | { kind: "shots"; scene: ShotScene }
  | {
    kind: "replay"; id: string; point: PointView; title: string; closable: boolean;
    /** Starts the playback again, at the shot or at the start of the point, when it changes. */
    turn: number; shotId: string | null; play: boolean;
  }
  | { kind: "form"; scene: FormScene };

type CourtView = ViewId | "follow" | "eyes";
const BEHIND: ViewOption<CourtView> = { id: "behind", short: "全体", name: "コートの後ろから" };
const SIDE: ViewOption<CourtView> = { id: "side", short: "横", name: "横から" };
const TOP: ViewOption<CourtView> = { id: "top", short: "真上", name: "真上から" };
const COURT_VIEWS = [BEHIND, SIDE, TOP];
const PLAYER_VIEWS: ViewOption<CourtView>[] = [BEHIND, { id: "follow", short: "追う", name: "選手を追いかける" }, { id: "eyes", short: "目線", name: "選手の目線" }, TOP];
const FORM_VIEWS: ViewOption<FormViewId>[] = [
  { id: "angle", short: "斜め", name: "斜め前から" }, { id: "side", short: "横", name: "横から" },
  { id: "behind", short: "後ろ", name: "後ろから" }, { id: "top", short: "真上", name: "真上から" },
];

const PROBLEM: Record<MotionProblem, string> = {
  missing: "3Dの動きがありません。",
  "signed-out": "ログインの有効期限が切れました。ページを読み込み直してください。",
  stale: "集計が更新されました。ページを読み込み直してください。",
  offline: "つながりません。電波のよい場所で、もう一度お試しください。",
  failed: "3Dの動きを読み込めませんでした。",
};

type Phase = "checking" | "ready" | "no-webgl" | "lost" | "failed";

/** True when the browser can draw 3D. The probe is released at once. */
function detectWebGL(): boolean {
  try {
    const gl = document.createElement("canvas").getContext("webgl2");
    gl?.getExtension("WEBGL_lose_context")?.loseContext();
    return gl !== null;
  } catch {
    return false;
  }
}

class Boundary extends Component<{ onError: () => void; children: ReactNode }, { failed: boolean }> {
  state = { failed: false };
  static getDerivedStateFromError() {
    return { failed: true };
  }
  componentDidCatch(error: unknown) {
    console.error("The 3D stage could not be drawn.", error);
    this.props.onError();
  }
  render() {
    return this.state.failed ? null : this.props.children;
  }
}

/** The same object for as long as its contents are the same. */
function useStable<T>(value: T): T {
  const text = JSON.stringify(value);
  // eslint-disable-next-line react-hooks/exhaustive-deps
  return useMemo(() => value, [text]);
}

/** The height of an element in steps of 8 pixels while it is on the page, else null. */
function useHeight(): [number | null, (element: HTMLElement | null) => (() => void) | undefined] {
  const [height, setHeight] = useState<number | null>(null);
  const ref = useCallback((element: HTMLElement | null) => {
    if (!element) return undefined;
    const observer = new ResizeObserver(() => setHeight(Math.ceil(element.offsetHeight / 8) * 8));
    observer.observe(element);
    return () => {
      observer.disconnect();
      setHeight(null);
    };
  }, []);
  return [height, ref];
}

/** Room for the caption and for the controls until they are on the page and measured. */
const CAPTION_PX = 48;
const FOOT_PX: Record<StageContent["kind"], number> = { shots: 16, replay: 88, form: 56 };

/** What the person chose in one scene. A new scene starts over. */
interface Own {
  sceneId: string;
  view: CourtView | FormViewId | null;
  picked: string | null;
  hovered: string | null;
  /** The camera was moved by hand. */
  moved: boolean;
  /** Counts the times a view was asked for, so that asking again brings the camera back. */
  turn: number;
}
const untouched = (sceneId: string): Own => ({ sceneId, view: null, picked: null, hovered: null, moved: false, turn: 0 });

function useOwn(sceneId: string): [Own, (next: Partial<Omit<Own, "sceneId">>) => void] {
  const [own, setOwn] = useState<Own>(() => untouched(sceneId));
  const change = useCallback((next: Partial<Omit<Own, "sceneId">>) => {
    setOwn((before) => ({ ...(before.sceneId === sceneId ? before : untouched(sceneId)), ...next }));
  }, [sceneId]);
  return [own.sceneId === sceneId ? own : untouched(sceneId), change];
}

function captionOf(content: StageContent): { title: string; note: string | null } {
  if (content.kind !== "replay") return content.scene;
  const { point } = content;
  return { title: content.title, note: `${point.context}${point.winnerSide ? ` · ペア${point.winnerSide}の得点` : ""}（${point.causeLabel}）` };
}

function Waiting({ state, figureFailed, withoutMotion }: { state: MotionState<unknown>; figureFailed: boolean; withoutMotion: string | null }) {
  if (state.status === "loading") {
    return (
      <p role="status" className={cn("flex items-center gap-2 rounded-full px-3 py-1.5 text-xs text-muted-foreground", GLASS)}>
        <Loader2 className="size-3.5 animate-spin motion-reduce:animate-none" aria-hidden />選手の動きを読み込んでいます
      </p>
    );
  }
  const problem = state.status === "problem" ? state.problem : null;
  const text = problem !== null ? PROBLEM[problem] : figureFailed ? "選手の姿を読み込めませんでした。" : withoutMotion;
  if (text === null) return null;
  const again = problem === "failed" || problem === "offline";
  return (
    <p role="status" className={cn("pointer-events-auto flex items-center gap-2 rounded-full px-3 py-1.5 text-xs", GLASS)}>
      {text}
      {state.status === "problem" && problem !== "missing" && (
        <button type="button" onClick={again ? state.retry : () => window.location.reload()} className="min-h-8 rounded-full px-2 font-medium text-primary">
          {again ? "もう一度" : "読み込み直す"}
        </button>
      )}
    </p>
  );
}

function CloseButton({ onClose }: { onClose: () => void }) {
  return (
    <button type="button" onClick={onClose} aria-label="ポイントを閉じる"
      className={cn("pointer-events-auto grid size-9 shrink-0 place-items-center rounded-full outline-none hover:bg-white/15 focus-visible:ring-3 focus-visible:ring-ring/60", GLASS)}>
      <ArrowLeft className="size-4.5" aria-hidden />
    </button>
  );
}

/** The page's 3D stage with its caption, views and playback. It stays mounted while the scenes change. */
export function Stage({ page, player, content, onReplay, onClose, onShot, onFormShot }: {
  page: AnalysisPage;
  /** Whose numbers the page shows; null until someone is chosen. */
  player: PlayerCard | null;
  content: StageContent;
  /** Plays a shot of the scene in its point. */
  onReplay: (shot: SceneShot & { pointId: string }) => void;
  onClose: () => void;
  /** The shot in play, or null outside a playback. */
  onShot: (shotId: string | null) => void;
  /** Puts another shot of a set on the stage. */
  onFormShot: (key: "a" | "b", shotId: string) => void;
}) {
  const reduced = useReducedMotion();
  const coarse = useCoarsePointer();
  const [phase, setPhase] = useState<Phase>("checking");
  const [attempt, setAttempt] = useState(0);
  const [visible, setVisible] = useState(true);
  const [wheelZoom, setWheelZoom] = useState(false);
  const [full, setFull] = useState(false);
  const [figureFailed, setFigureFailed] = useState(false);
  const [layout, setLayout] = useState<FormLayout>("over");
  const [captionPx, captionRef] = useHeight();
  const [footPx, footRef] = useHeight();
  const host = useRef<HTMLDivElement>(null);
  const [board] = useState(() => new LabelBoard());

  // The check reads the browser, so it runs after mounting.
  // eslint-disable-next-line react-hooks/set-state-in-effect
  useEffect(() => setPhase(detectWebGL() ? "ready" : "no-webgl"), [attempt]);
  useEffect(() => {
    const element = host.current;
    if (!element) return;
    const observer = new IntersectionObserver(([entry]) => setVisible(entry.isIntersecting), { rootMargin: "80px" });
    observer.observe(element);
    return () => observer.disconnect();
  }, [phase]);
  useEffect(() => {
    const onChange = () => setFull(document.fullscreenElement !== null && document.fullscreenElement === host.current);
    document.addEventListener("fullscreenchange", onChange);
    return () => document.removeEventListener("fullscreenchange", onChange);
  }, []);

  const scene = content.kind === "shots" ? content.scene : null;
  const form = content.kind === "form" ? content.scene : null;
  const replay = content.kind === "replay" ? content : null;
  // Each measure of a form is looked at from its own side, so it is a scene of its own for the camera.
  const sceneId = scene?.id ?? (form ? `${form.id}:${form.measure}` : replay!.id);
  const [own, change] = useOwn(sceneId);
  const setPicked = useCallback((picked: string | null) => change({ picked }), [change]);
  const setHovered = useCallback((hovered: string | null) => change({ hovered }), [change]);
  const setMoved = useCallback(() => change({ moved: true }), [change]);
  const showView = (view: CourtView | FormViewId) => change({ view, moved: false, turn: own.turn + 1 });

  const source = { matchId: page.match.id, generation: page.match.generation };
  // The moment on the court: a playback, or the still of the chosen (or typical) shot of a scene.
  const still = scene === null ? null : scene.shots.find(({ shotId }) => shotId === (own.picked ?? scene.stillShotId)) ?? null;
  const wantedPoint = replay ? replay.point.id : (still?.pointId ?? null);
  const pointId = useSettled(wantedPoint, replay ? 0 : 280);
  const motion = usePointClip(source, phase === "ready" ? pointId : null);
  const clip = motion.status === "ready" && motion.value.pointId === wantedPoint ? motion.value : null;
  const point = useMemo(() => (wantedPoint === null ? null : page.points.find(({ id }) => id === wantedPoint) ?? null), [page.points, wantedPoint]);
  const at = replay ? replay.shotId : (still?.shotId ?? null);
  const playing = replay !== null && replay.play;
  const turn = replay?.turn ?? 0;
  const isStill = scene !== null;
  const moment = useMemo(() => {
    if (!clip || !point) return null;
    const range = replayRange(clip, point.shots);
    const shot = at === null ? null : point.shots.find(({ id }) => id === at) ?? null;
    const lead = playing && !reduced ? SHOT_LEAD_SEC : 0;
    const clock = new PlaybackClock(range.start, range.end, { at: shot ? shot.timeSec - lead : range.start });
    return { clip, clock, contacts: point.shots.map(({ timeSec }) => timeSec), still: isStill };
    // A new scene starts its own clock, also for the same point.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [clip, point, at, playing, reduced, sceneId, turn, isStill]);
  useEffect(() => {
    if (moment && playing && !reduced) moment.clock.play();
    return () => moment?.clock.pause();
  }, [moment, playing, reduced]);
  const { swing, waiting, withoutMotion } = useSwing(source, phase === "checking" ? null : form, reduced);

  const side = scene ? scene.side : (player?.side ?? "A");
  const courtOptions = scene ? COURT_VIEWS : player ? PLAYER_VIEWS : COURT_VIEWS;
  const courtView = courtOptions.find(({ id }) => id === own.view)?.id ?? scene?.view ?? "behind";
  const formViewId = form ? (FORM_VIEWS.find(({ id }) => id === own.view)?.id ?? form.view) : "angle";
  const camera = useStable(((): Shot => {
    if (form) return { kind: "view", view: formView(form, formViewId, layout) };
    if (player && courtView === "follow") return { kind: "follow", playerId: player.id, azimuthDeg: side === "A" ? 24 : 204 };
    if (player && courtView === "eyes") return { kind: "eyes", playerId: player.id, toward: side === "A" ? 1 : -1 };
    return { kind: "view", view: standingView(courtView === "side" || courtView === "top" ? courtView : "behind", side, scene ? (scene.box ?? undefined) : rallyBox(side), scene?.raised) };
  })());

  const focusId = own.hovered ?? own.picked;
  const focused = scene?.shots.find(({ shotId }) => shotId === focusId) ?? null;
  const pickedShot = own.picked !== null && focused?.shotId === own.picked ? focused : null;
  const pathsOfPoint = useMemo(() => {
    if (content.kind !== "replay") return null;
    const shots = content.point.shots.map((shot): SceneShot => ({
      shotId: shot.id, pointId: content.point.id, tone: shot.hitterSide ?? "none", flight: page.flights[shot.id] ?? null,
      contact: null, landing: shot.landing, label: shot.label,
    }));
    return { shots, tones: [{ id: "A", label: "ペアA", color: PAIR_COLOR.A, count: 0 }, { id: "B", label: "ペアB", color: PAIR_COLOR.B, count: 0 }] };
  }, [content, page.flights]);
  const [onNow, setOnNow] = useState<string | null>(null);
  const report = useCallback((shotId: string | null) => {
    setOnNow(shotId);
    onShot(shotId);
  }, [onShot]);
  const drawn = useMemo(() => {
    if (scene) return { shots: scene.shots, tones: scene.tones, zones: scene.zones, marks: scene.marks, pickable: true, animate: !reduced };
    if (pathsOfPoint === null) return null;
    // In a playback only the path of the ball in play is drawn: the whole rally would cover the players.
    const current = pathsOfPoint.shots.filter(({ shotId }) => shotId === onNow);
    return { shots: current, tones: pathsOfPoint.tones, zones: [], marks: "landing" as const, pickable: false, animate: false };
  }, [scene, pathsOfPoint, onNow, reduced]);

  const caption = captionOf(content);
  // The subject is fitted into the part of the picture that the caption and the controls leave free.
  const [top, bottom] = [captionPx ?? CAPTION_PX, footPx ?? FOOT_PX[content.kind]];
  const covered = useMemo((): Insets => {
    const beside = content.kind === "form" ? 20 : 8;
    return { top: top + 14, bottom: bottom + 16, left: beside, right: beside };
  }, [content.kind, top, bottom]);
  const notice = (
    <Waiting state={(form ? waiting : motion) ?? { status: "idle" }} figureFailed={figureFailed}
      withoutMotion={withoutMotion.length > 0 ? `${withoutMotion.map(({ label }) => label).join("と")}のこの1本は、3Dの動きがありません。` : null} />
  );
  if (phase === "no-webgl" || phase === "lost" || phase === "failed") {
    return (
      <div className="flex h-full flex-col gap-2 bg-background px-3 pt-2 pb-3 lg:px-5 lg:pt-4" data-testid="stage" data-stage-phase={phase} data-stage-scene={sceneId}>
        <div className="flex items-start gap-2">
          {replay?.closable && <CloseButton onClose={onClose} />}
          <Caption {...caption}>{form && <SetLegend scene={form} />}</Caption>
          <p role="status" className="max-w-44 shrink-0 text-right text-[11px] leading-snug text-muted-foreground">
            {phase === "no-webgl" ? "3Dを表示できないブラウザーのため、図で示します。" : "3Dの表示が止まったため、図で示します。"}
            {phase !== "no-webgl" && (
              <button type="button" onClick={() => setAttempt((n) => n + 1)} className="mt-1 ml-auto flex min-h-9 items-center gap-1 rounded-full border px-3 text-foreground">
                <RotateCcw className="size-3.5" aria-hidden />3Dをもう一度試す
              </button>
            )}
          </p>
        </div>
        <div className="min-h-0 flex-1">
          {form && <FlatForm scene={form} clips={swing?.clips ?? null} />}
          {scene && <FlatCourt {...scene} focusId={null} onReplay={onReplay} />}
          {pathsOfPoint && <FlatCourt {...pathsOfPoint} title={caption.title} side={side} zones={[]} marks="landing" focusId={replay!.shotId} onReplay={null} />}
        </div>
        {scene && <ToneLegend scene={scene} />}
        {form && notice}
      </div>
    );
  }

  const place = form ? "studio" : "court";
  const hiddenId = player && !form && courtView === "eyes" ? player.id : null;
  const values = form && { a: valueText(form, 0), b: valueText(form, 1) };
  return (
    <div ref={host} className="relative isolate h-full overflow-hidden bg-background select-none" data-testid="stage" data-stage-phase={phase} data-stage-scene={sceneId}
      onPointerDown={() => setWheelZoom(true)} onPointerLeave={() => setWheelZoom(false)}>
      <div className="absolute inset-0" aria-hidden>
        {phase === "ready" && (
          <Boundary key={attempt} onError={() => setPhase("failed")}>
            <StageWorld
              visible={visible}
              board={board}
              camera={{
                shot: camera, nonce: `${sceneId}:${form ? `${formViewId}:${layout}` : courtView}:${own.turn}`, place, covered,
                animate: !reduced, wheelZoom: wheelZoom || full, fullTouch: full, onManual: setMoved,
              }}
              players={page.players}
              selectedId={player?.id ?? null}
              hiddenId={hiddenId}
              moment={form ? null : moment}
              shots={drawn && { ...drawn, focusId, coarse, onHover: setHovered, onPick: setPicked }}
              form={form && swing && { scene: form, swing, view: formViewId, layout, coarse, onPick: onFormShot }}
              onLost={() => setPhase("lost")}
              onFigureFailed={() => setFigureFailed(true)}
            />
          </Boundary>
        )}
      </div>
      {/* Going from the court to the studio is a cut through the dark. */}
      <div key={place} aria-hidden className="pointer-events-none absolute inset-0 animate-out bg-background fill-mode-forwards duration-500 fade-out motion-reduce:hidden" />
      <div className="pointer-events-none absolute inset-0 overflow-hidden">
        {scene && <ZoneLabels scene={scene} board={board} />}
        {form ? <FormLabels scene={form} values={values!} named={layout === "beside"} board={board} /> : <PlayerTags players={page.players} selectedId={player?.id ?? null} board={board} />}
        <div ref={board.ref("callout")} className="absolute top-0 left-0 z-10">
          {focused && (
            <div className={cn("flex -translate-x-1/2 -translate-y-[calc(100%+8px)] items-center gap-2 rounded-xl px-2.5 py-1.5 text-xs whitespace-nowrap", GLASS)} data-testid="stage-callout">
              <span>{focused.label}</span>
              {pickedShot?.pointId != null && (
                <button type="button" onClick={() => onReplay({ ...pickedShot, pointId: pickedShot.pointId! })}
                  className="pointer-events-auto inline-flex min-h-8 items-center gap-1 rounded-full bg-primary px-3 font-medium text-primary-foreground outline-none hover:bg-primary/85 focus-visible:ring-3 focus-visible:ring-ring/60">
                  <Play className="size-3 fill-current" aria-hidden />再生
                </button>
              )}
            </div>
          )}
        </div>
      </div>
      <div className="pointer-events-none absolute inset-x-0 top-0 flex items-start gap-3 bg-linear-to-b from-background/85 to-transparent px-3 pt-2 pb-8 lg:px-5 lg:pt-4">
        <div ref={captionRef} className="flex min-w-0 flex-1 items-center gap-2.5">
          {replay?.closable && <CloseButton onClose={onClose} />}
          <Caption {...caption}>{form && <SetLegend scene={form} />}</Caption>
        </div>
        <div className="flex shrink-0 items-center gap-1.5">
          {form ? <ViewSwitch value={formViewId} options={FORM_VIEWS} onChange={showView} /> : <ViewSwitch value={courtView} options={courtOptions} onChange={showView} />}
          <button type="button" aria-label={full ? "全画面を終える" : "全画面で見る"}
            onClick={() => (full ? document.exitFullscreen() : host.current?.requestFullscreen?.())}
            className={cn("pointer-events-auto hidden size-10 place-items-center rounded-full outline-none hover:bg-white/15 focus-visible:ring-3 focus-visible:ring-ring/60 sm:grid", GLASS)}>
            {full ? <Minimize2 className="size-4.5" aria-hidden /> : <Maximize2 className="size-4.5" aria-hidden />}
          </button>
        </div>
      </div>
      {scene && <div ref={footRef} className="pointer-events-none absolute bottom-2.5 left-3 lg:bottom-4 lg:left-5"><ToneLegend scene={scene} /></div>}
      <div className="pointer-events-none absolute inset-x-0 bottom-0 flex flex-col items-center gap-2 px-2 pb-2 lg:px-5 lg:pb-5">
        {notice}
        {replay && moment && (
          <div ref={footRef} className="w-full max-w-2xl"><ReplayControls key={sceneId} clock={moment.clock} shots={replay.point.shots} onShot={report} /></div>
        )}
        {form && swing && (
          <div ref={footRef} className="w-full max-w-2xl"><SwingControls key={form.id} clock={swing.clock} layout={layout} onLayout={form.actors.length > 1 ? setLayout : null} /></div>
        )}
      </div>
      {own.moved && (
        <button type="button" onClick={() => change({ moved: false, turn: own.turn + 1 })}
          className={cn("absolute top-14 right-3 inline-flex h-9 items-center gap-1.5 rounded-full px-3 text-xs outline-none hover:bg-white/15 focus-visible:ring-3 focus-visible:ring-ring/60 lg:top-17 lg:right-5", GLASS)}>
          <Undo2 className="size-3.5" aria-hidden />視点を戻す
        </button>
      )}
    </div>
  );
}

function valueText({ actors, measure }: FormScene, index: 0 | 1): string | null {
  const value = actors[index]?.shot.values[measure];
  return value === undefined ? null : formValue(measure, value);
}
