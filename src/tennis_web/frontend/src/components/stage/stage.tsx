"use client";

import { ArrowLeft, Maximize2, Minimize2, Play, RotateCcw, Undo2 } from "lucide-react";
import { Component, type ReactNode, useCallback, useEffect, useMemo, useRef, useState } from "react";

import { StageBackdrop } from "@/components/court/court-backdrop";
import { formValue } from "@/lib/analysis/form";
import type { AnalysisPage, PointView } from "@/lib/analysis/page-model";
import type { PlayerCard } from "@/lib/analysis/players";
import { type Insets, rallyBox, standingView, type ViewId } from "@/lib/stage/camera";
import { PlaybackClock } from "@/lib/stage/clock";
import { type FormLayout, type FormScene, formView, type FormViewId } from "@/lib/stage/form-scene";
import { replayRange, SHOT_LEAD_SEC } from "@/lib/stage/replay";
import { type SceneShot, sceneView, type ShotScene } from "@/lib/stage/scene";
import { pointPaths } from "@/lib/stage/section-scenes";
import { cn } from "@/lib/utils";

import { LabelBoard } from "./labels";
import { afterPaint, canDraw3D } from "./prepare";
import { ReplayControls } from "./replay-controls";
import { FlatCourt, FlatForm } from "./stage-flat";
import { StageNotice } from "./stage-notice";
import { Caption, FormLabels, GLASS, PlayerTags, SetLegend, ToneLegend, type ViewOption, ViewSwitch, ZoneLabels } from "./stage-parts";
import { SwingControls } from "./swing-controls";
import type { Shot } from "./three/stage-canvas";
import { useBig } from "./use-big";
import { useCoarsePointer, useReducedMotion } from "./use-media";
import { usePointClip } from "./use-motion";
import { useSettled } from "./use-settled";
import { useFolded, useHeight, useSize } from "./use-size";
import { useStageWorld } from "./use-stage-world";
import { useSwing } from "./use-swing";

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

type Phase = "checking" | "ready" | "no-webgl" | "lost" | "failed";

/** Why the drawings stand in for the 3D. */
const NO_3D = {
  "no-webgl": "3Dを表示できないブラウザーのため、図で示します。",
  lost: "3Dの表示が止まったため、図で示します。",
  failed: "3Dを表示できなかったため、図で示します。",
};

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

/** The value, or while it is kept the one from before. */
function useKept<T>(value: T, keep: boolean): T {
  const [last, setLast] = useState(value);
  if (!keep && last !== value) setLast(value);
  return keep ? last : value;
}

/** How often the value has changed since the first one. */
function useChanges<T>(value: T): number {
  const [seen, setSeen] = useState({ value, changes: 0 });
  if (seen.value !== value) setSeen({ value, changes: seen.changes + 1 });
  return seen.changes;
}

/** Room for the caption and for the controls until they are on the page and measured. */
const CAPTION_PX = 48;
const FOOT_PX: Record<StageContent["kind"], number> = { shots: 16, replay: 72, form: 48 };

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

function CloseButton({ onClose }: { onClose: () => void }) {
  return (
    <button type="button" onClick={onClose} aria-label="ポイントを閉じる"
      className={cn("pointer-events-auto grid size-9 shrink-0 place-items-center rounded-full outline-none hover:bg-white/15 focus-visible:ring-3 focus-visible:ring-ring/60", GLASS)}>
      <ArrowLeft className="size-4.5" aria-hidden />
    </button>
  );
}

/** The page's 3D stage with its caption, views and playback. It stays mounted while the scenes change. */
export function Stage({ page, player, content: wanted, spread, onSpread, onReplay, onClose, onShot, onFormShot }: {
  page: AnalysisPage;
  /** Whose numbers the page shows; null until someone is chosen. */
  player: PlayerCard | null;
  content: StageContent;
  /** The stage lies over the whole page, where the browser cannot give it the screen. */
  spread: boolean;
  onSpread: (spread: boolean) => void;
  /** Plays a shot of the scene in its point. */
  onReplay: (shot: SceneShot & { pointId: string }) => void;
  onClose: () => void;
  /** The shot in play: null before the first contact, undefined while nothing is played back. */
  onShot: (shotId: string | null | undefined) => void;
  /** Puts another shot of a set on the stage. */
  onFormShot: (key: "a" | "b", shotId: string) => void;
}) {
  const reduced = useReducedMotion();
  const coarse = useCoarsePointer();
  const [phase, setPhase] = useState<Phase>("checking");
  const [attempt, setAttempt] = useState(0);
  const stop = useCallback((why: "failed" | "lost") => {
    setPhase(why);
    onSpread(false);
  }, [onSpread]);
  const fail = useCallback(() => stop("failed"), [stop]);
  const { World } = useStageWorld(phase === "ready", fail);
  const in3D = phase === "checking" || phase === "ready";
  const [drawn3D, setDrawn3D] = useState(false);
  const onDrawn = useCallback(() => setDrawn3D(true), []);
  const [figures, setFigures] = useState<"waiting" | "ready" | "failed">("waiting");
  const [figureAttempt, setFigureAttempt] = useState(0);
  const [wheelZoom, setWheelZoom] = useState(false);
  const [layout, setLayout] = useState<FormLayout>("over");
  const [captionPx, captionRef] = useHeight();
  const [footPx, footRef] = useHeight();
  const host = useRef<HTMLDivElement>(null);
  const [big, toggleBig] = useBig(host, spread, onSpread);
  const [board] = useState(() => new LabelBoard());
  // On a phone the stage can be folded away: nothing plays, changes or is read for it until it is back.
  const folded = useFolded(host, phase);
  const size = useSize(host, in3D && !drawn3D);
  const content = useKept(wanted, folded);

  // The 3D starts after the text is on the screen.
  useEffect(() => afterPaint(() => setPhase(canDraw3D(attempt > 0) ? "ready" : "no-webgl")), [attempt]);

  const scene = content.kind === "shots" ? content.scene : null;
  const form = content.kind === "form" ? content.scene : null;
  const replay = content.kind === "replay" ? content : null;
  const place = form ? "studio" : "court";
  const cuts = useChanges(place);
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
    const clock = new PlaybackClock(range.start, range.end, shot ? { at: shot.timeSec - lead, toward: shot.timeSec } : {});
    return { clip, clock, contacts: point.shots.map(({ timeSec }) => timeSec), still: isStill };
    // A new scene starts its own clock, also for the same point.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [clip, point, at, playing, reduced, sceneId, turn, isStill]);
  useEffect(() => {
    if (moment && playing && !reduced) moment.clock.play();
    return () => moment?.clock.pause();
  }, [moment, playing, reduced]);
  const { swing, waiting, withoutMotion } = useSwing(source, phase === "checking" ? null : form, reduced);
  useEffect(() => {
    moment?.clock.suspend(folded);
    swing?.clock.suspend(folded);
  }, [moment, swing, folded]);

  const side = scene ? scene.side : (player?.side ?? "A");
  const courtOptions = scene ? COURT_VIEWS : player ? PLAYER_VIEWS : COURT_VIEWS;
  const courtView = courtOptions.find(({ id }) => id === own.view)?.id ?? scene?.view ?? "behind";
  const formViewId = form ? (FORM_VIEWS.find(({ id }) => id === own.view)?.id ?? form.view) : "angle";
  const camera = useStable(((): Shot => {
    if (form) return { kind: "view", view: formView(form, formViewId, layout) };
    if (player && courtView === "follow") return { kind: "follow", playerId: player.id, azimuthDeg: side === "A" ? 24 : 204 };
    if (player && courtView === "eyes") return { kind: "eyes", playerId: player.id, toward: side === "A" ? 1 : -1 };
    const standing = courtView === "side" || courtView === "top" ? courtView : "behind";
    return { kind: "view", view: scene ? sceneView(scene, standing) : standingView(standing, side, rallyBox(side)) };
  })());

  const focusId = own.hovered ?? own.picked;
  const focused = scene?.shots.find(({ shotId }) => shotId === focusId) ?? null;
  const pickedShot = own.picked !== null && focused?.shotId === own.picked ? focused : null;
  const pathsOfPoint = useMemo(() => (content.kind === "replay" ? pointPaths(page, content.point) : null), [content, page]);
  const [onNow, setOnNow] = useState<string | null | undefined>(undefined);
  const report = useCallback((shotId: string | null | undefined) => {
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
  // The subject is fitted into the part of the picture that the caption and the controls leave free, on the court with the names over the farther heads.
  const [top, bottom] = [captionPx ?? CAPTION_PX, footPx ?? FOOT_PX[content.kind]];
  const covered = useMemo((): Insets => {
    const [over, beside] = content.kind === "form" ? [14, 20] : [28, 8];
    return { top: top + over, bottom: bottom + 16, left: beside, right: beside };
  }, [content.kind, top, bottom]);
  const stillCourt = useMemo(() => (place === "court" ? <StageBackdrop size={size && { ...size, covered }} /> : null), [place, size, covered]);
  const reading = (form ? waiting : motion) ?? { status: "idle" as const };
  const notice = (
    <StageNotice
      motion={reading}
      figures={{ failed: in3D && figures === "failed", retry: () => { setFigures("waiting"); setFigureAttempt((n) => n + 1); } }}
      loading={reading.status === "loading" || (in3D && (World === null || (figures === "waiting" && (form ? swing : moment) !== null)))}
      withoutMotion={withoutMotion.length > 0 ? `${withoutMotion.map(({ label }) => label).join("と")}のこの1本は、3Dの動きがありません。` : null}
    />
  );
  if (phase === "no-webgl" || phase === "lost" || phase === "failed") {
    // When a second try fails too, the page may be older than the files it asks for.
    const reload = phase === "failed" && attempt > 0;
    return (
      <div ref={host} inert={folded} className="h-full overflow-hidden bg-background [container:stage/size]" data-testid="stage" data-stage-phase={phase} data-stage-scene={sceneId}>
        {/* On a low stage the text stands beside the drawing, which then has the whole height. */}
        <div className="grid size-full grid-cols-[minmax(0,1fr)_45%] grid-rows-[minmax(0,1fr)_auto] gap-x-3 gap-y-2 px-3 pt-2 pb-3 high-stage:grid-cols-1 high-stage:grid-rows-[auto_minmax(0,1fr)_auto] lg:px-5 lg:pt-4">
          <div className="flex flex-col gap-2 high-stage:flex-row high-stage:justify-between">
            <div className="flex min-w-0 items-start gap-2">
              {replay?.closable && <CloseButton onClose={onClose} />}
              <Caption {...caption}>{form && <SetLegend scene={form} />}</Caption>
            </div>
            <p role="status" className="max-w-44 shrink-0 text-[11px] leading-snug text-muted-foreground high-stage:text-right">
              {NO_3D[phase]}
              {phase !== "no-webgl" && (
                <button type="button" onClick={() => {
                  if (reload) return window.location.reload();
                  setDrawn3D(false);
                  setAttempt((n) => n + 1);
                }}
                  className="mt-1 flex min-h-9 items-center gap-1 rounded-full border px-3 text-foreground high-stage:ml-auto">
                  <RotateCcw className="size-3.5" aria-hidden />{reload ? "ページを読み込み直す" : "3Dをもう一度試す"}
                </button>
              )}
            </p>
          </div>
          <div className="col-start-2 row-span-2 row-start-1 min-h-0 high-stage:col-start-1 high-stage:row-span-1 high-stage:row-start-2">
            {form && <FlatForm scene={form} clips={swing?.clips ?? null} />}
            {scene && <FlatCourt {...scene} focusId={null} onReplay={onReplay} />}
            {pathsOfPoint && <FlatCourt {...pathsOfPoint} title={caption.title} side={side} zones={[]} marks="landing" focusId={replay!.shotId} onReplay={null} />}
          </div>
          <div>
            {scene && <ToneLegend scene={scene} />}
            {form && notice}
          </div>
        </div>
      </div>
    );
  }

  const hiddenId = player && !form && courtView === "eyes" ? player.id : null;
  const values = form && { a: valueText(form, 0), b: valueText(form, 1) };
  return (
    <div ref={host} inert={folded} className={cn("isolate overflow-hidden bg-background select-none [container:stage/size]", spread ? "fixed inset-0" : "relative h-full")} data-testid="stage" data-stage-phase={phase} data-stage-scene={sceneId}
      onPointerDown={() => setWheelZoom(true)} onPointerLeave={() => setWheelZoom(false)}>
      {stillCourt}
      <div className={cn("absolute inset-0 transition-opacity duration-500 motion-reduce:transition-none", !drawn3D && "opacity-0")} aria-hidden>
        {phase === "ready" && World && (
          <Boundary key={attempt} onError={fail}>
            <World
              board={board}
              camera={{
                shot: camera, nonce: `${sceneId}:${form ? `${formViewId}:${layout}` : courtView}:${own.turn}`, place, covered,
                animate: !reduced, wheelZoom: wheelZoom || big, fullTouch: big, onManual: setMoved,
              }}
              players={page.players}
              selectedId={player?.id ?? null}
              hiddenId={hiddenId}
              moment={form ? null : moment}
              shots={drawn && { ...drawn, focusId, coarse, onHover: setHovered, onPick: setPicked }}
              form={form && swing && { scene: form, swing, view: formViewId, layout, coarse, onPick: onFormShot }}
              onDrawn={onDrawn}
              onLost={() => stop("lost")}
              figureAttempt={figureAttempt}
              onFigures={setFigures}
            />
          </Boundary>
        )}
      </div>
      {/* Going from the court to the studio is a cut through the dark. */}
      {cuts > 0 && <div key={cuts} aria-hidden className="pointer-events-none absolute inset-0 animate-out bg-background fill-mode-forwards duration-500 fade-out motion-reduce:hidden" />}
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
        <div ref={captionRef} className="mr-auto min-w-0">
          <div ref={board.ref("cover:caption")} className="flex items-center gap-2.5">
            {replay?.closable && <CloseButton onClose={onClose} />}
            <Caption {...caption}>{form && <SetLegend scene={form} />}</Caption>
          </div>
        </div>
        <div ref={board.ref("cover:views")} className="relative flex shrink-0 items-center gap-1.5">
          {form ? <ViewSwitch value={formViewId} options={FORM_VIEWS} onChange={showView} /> : <ViewSwitch value={courtView} options={courtOptions} onChange={showView} />}
          {/* Under the views where the stage is narrow, so that the caption keeps its width. */}
          <button ref={board.ref("cover:big")} type="button" aria-label={big ? "全画面を終える" : "全画面で見る"} onClick={toggleBig}
            className={cn("pointer-events-auto absolute top-full right-0 mt-1.5 grid size-10 place-items-center rounded-full outline-none hover:bg-white/15 focus-visible:ring-3 focus-visible:ring-ring/60 @xl/stage:static @xl/stage:mt-0", GLASS)}>
            {big ? <Minimize2 className="size-4.5" aria-hidden /> : <Maximize2 className="size-4.5" aria-hidden />}
          </button>
        </div>
      </div>
      {scene && <div ref={footRef} className="pointer-events-none absolute bottom-2.5 left-3 lg:bottom-4 lg:left-5"><ToneLegend scene={scene} /></div>}
      <div className="pointer-events-none absolute inset-x-0 bottom-0 flex flex-col items-center gap-2 px-2 pb-2 lg:px-5 lg:pb-5">
        {notice}
        {replay && moment && (
          <div ref={footRef} className="w-full max-w-2xl">
            <div ref={board.ref("cover:controls")}><ReplayControls key={sceneId} clock={moment.clock} shots={replay.point.shots} onShot={report} /></div>
          </div>
        )}
        {form && swing && (
          <div ref={footRef} className="w-full max-w-2xl">
            <div ref={board.ref("cover:controls")}><SwingControls key={form.id} clock={swing.clock} layout={layout} onLayout={form.actors.length > 1 ? setLayout : null} /></div>
          </div>
        )}
      </div>
      {own.moved && (
        <button type="button" onClick={() => change({ moved: false, turn: own.turn + 1 })}
          className={cn("absolute top-13.5 right-14.5 inline-flex h-10 items-center gap-1.5 rounded-full px-3 text-xs outline-none hover:bg-white/15 focus-visible:ring-3 focus-visible:ring-ring/60 @xl/stage:right-3 lg:top-17 lg:right-5", GLASS)}>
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
