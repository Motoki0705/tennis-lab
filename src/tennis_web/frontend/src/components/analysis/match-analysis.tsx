"use client";

import { motion, useReducedMotion } from "motion/react";
import { useSearchParams } from "next/navigation";
import { type ComponentType, memo, useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState, useSyncExternalStore } from "react";

import { DemoBanner } from "@/components/match/demo-banner";
import { Stage, type StageContent } from "@/components/stage/stage";
import { useSettled } from "@/components/stage/use-settled";
import { Skeleton } from "@/components/ui/skeleton";
import type { AnalysisPage } from "@/lib/analysis/page-model";
import { nameToRemember, type PlayerCard, queryWith, REMEMBERED_PLAYER_KEY, resolveSelection } from "@/lib/analysis/players";
import { changeFormChoice, formStudy } from "@/lib/analysis/form-study";
import { ANALYSIS_SECTIONS, sectionAnchor, type SectionId } from "@/lib/analysis/sections";
import { formScene } from "@/lib/stage/form-scene";
import { isShotSection, openingPoint, sectionScene } from "@/lib/stage/section-scenes";
import { cn } from "@/lib/utils";

import { DataNotes } from "./data-notes";
import type { DrawerList, DrawerTarget, OpenDrawer } from "./drawer-state";
import { FormSection } from "./form-section";
import { FormationSection } from "./formation-section";
import { GameFlow } from "./game-flow";
import { Insights } from "./insights";
import { KeyNumbers } from "./key-numbers";
import { Losses } from "./losses";
import { PlacementSection } from "./placement-section";
import { PlayerChooser } from "./player-chooser";
import { PointPanel } from "./point-panel";
import { PointsSection } from "./points-section";
import { PressureSection } from "./pressure-section";
import { SectionChips } from "./section-chips";
import { ServeSection } from "./serve-section";
import { ShotGrid } from "./shot-grid";
import { TopBar } from "./top-bar";
import { useActiveSection } from "./use-active-section";

export interface SectionProps {
  page: AnalysisPage;
  player: PlayerCard;
  open: OpenDrawer;
  /** The part of the section the person chose; the stage shows its shots alone. */
  focus: string | null;
  setFocus: (focus: string | null) => void;
}

/** The component of each implemented section. */
export const SECTION_VIEWS: Record<SectionId, ComponentType<SectionProps>> = {
  flow: GameFlow,
  "key-numbers": KeyNumbers,
  losses: Losses,
  shots: ShotGrid,
  form: FormSection,
  formation: FormationSection,
  pressure: PressureSection,
  serve: ServeSection,
  placement: PlacementSection,
  points: PointsSection,
};

/** One section of the page. It renders again only for another player or another part of itself, not while the stage plays or another section changes. */
const SectionSlot = memo(function SectionSlot({ id, page, player, open, focus, onFocus, hold }: Omit<SectionProps, "setFocus"> & {
  id: SectionId;
  onFocus: (id: SectionId, focus: string | null) => void;
  /** The person is on this section: the stage stays with it. */
  hold: (id: SectionId, at: "here") => void;
}) {
  const View = SECTION_VIEWS[id];
  const setFocus = useCallback((part: string | null) => onFocus(id, part), [onFocus, id]);
  return (
    <div onPointerDownCapture={() => hold(id, "here")} onFocusCapture={() => hold(id, "here")}>
      <View page={page} player={player} open={open} focus={focus} setFocus={setFocus} />
    </div>
  );
});

/**
 * The browser's remembered display name: undefined during the server render
 * and hydration, null when nothing is remembered or the storage cannot be read
 * (then the page asks who to show).
 */
function subscribeStorage(callback: () => void) {
  window.addEventListener("storage", callback);
  return () => window.removeEventListener("storage", callback);
}
function readRemembered(): string | null {
  try {
    return window.localStorage.getItem(REMEMBERED_PLAYER_KEY);
  } catch {
    return null;
  }
}
function useRememberedName(): string | null | undefined {
  return useSyncExternalStore(subscribeStorage, readRemembered, () => undefined);
}

function remember(card: PlayerCard) {
  const name = nameToRemember(card);
  if (name === null) return;
  try {
    window.localStorage.setItem(REMEMBERED_PLAYER_KEY, name);
  } catch {
    // Without storage the next visit asks again, which is the same as a first visit.
  }
}

/**
 * Updates the query in place. The player and the point replace the current
 * history entry: switching is a view of the same page, so Back leaves the
 * match instead of stepping through players, and every history step on a
 * match page re-checks access with a full reload (`MatchHistoryGuard`).
 */
function replaceQuery(updates: Readonly<Record<string, string | null>>) {
  const query = queryWith(window.location.search, updates);
  window.history.replaceState(null, "", `${window.location.pathname}${query}${window.location.hash}`);
}

export function MatchAnalysis({ page }: { page: AnalysisPage }) {
  const params = useSearchParams();
  const remembered = useRememberedName();
  const selection = resolveSelection(page.players, params.get("player"), remembered);
  const selectedId = selection.state === "selected" ? selection.playerId : null;
  const selected = page.players.find(({ id }) => id === selectedId) ?? null;
  const reduceMotion = useReducedMotion();
  const [frame, setFrame] = useState<HTMLDivElement | null>(null);

  // A remembered player is written into the URL, so the page can be shared as shown.
  // Once the person has chosen on this page, the page shows their choice only: the
  // render between saving the name and the URL update must not read it as remembered.
  const [chosen, setChosen] = useState(false);
  const [fromMemory, setFromMemory] = useState<string | null>(null);
  const rememberedId = !chosen && selection.state === "selected" && selection.source === "remembered" ? selection.playerId : null;
  if (rememberedId !== null && fromMemory !== rememberedId) setFromMemory(rememberedId);
  useEffect(() => {
    if (rememberedId !== null) replaceQuery({ player: rememberedId });
  }, [rememberedId]);

  // Keep the section in view at the same place when the content above it changes height.
  const anchor = useRef<{ id: string; top: number } | null>(null);
  const chips = useRef<HTMLElement>(null);
  useLayoutEffect(() => {
    const saved = anchor.current;
    anchor.current = null;
    const element = saved && document.getElementById(saved.id);
    if (!saved || !element) return;
    const shift = element.getBoundingClientRect().top - saved.top;
    if (Math.abs(shift) >= 1) window.scrollBy({ top: shift, behavior: "instant" });
  }, [selectedId]);

  const { active, hold } = useActiveSection(selected !== null, chips);
  const choose = useCallback((playerId: string) => {
    const card = page.players.find(({ id }) => id === playerId);
    if (!card) throw new Error(`Player ${playerId} is not in this match.`);
    const edge = chips.current?.getBoundingClientRect().bottom ?? 0;
    const sections = [...document.querySelectorAll<HTMLElement>("[data-analysis-section]")];
    const inView = sections.find((element) => element.getBoundingClientRect().bottom > edge);
    anchor.current = inView ? { id: inView.id, top: inView.getBoundingClientRect().top } : null;
    remember(card);
    setChosen(true);
    replaceQuery({ player: playerId });
  }, [page.players]);
  const jump = useCallback((id: SectionId) => {
    const element = document.getElementById(sectionAnchor(id));
    // The focus holds the section where it is now, so the hold at the top comes after it.
    element?.querySelector<HTMLElement>("h2")?.focus({ preventScroll: true });
    hold(id, "top");
    element?.scrollIntoView({ behavior: reduceMotion ? "instant" : "smooth", block: "start" });
  }, [reduceMotion, hold]);

  // The panel: the point and shot live in the URL, a list only while it is open.
  const [list, setList] = useState<DrawerList | null>(null);
  const [listOpen, setListOpen] = useState(false);
  const [stageClosed, setStageClosed] = useState(false);
  /** Counts the times a point was opened, so that choosing the same shot again plays it again. */
  const [opened, setOpened] = useState(0);
  const urlPoint = params.get("point");
  const urlShot = params.get("shot");
  const open = useCallback<OpenDrawer>((target: DrawerTarget) => {
    if (target.kind === "list") {
      setList(target.list);
      setListOpen(true);
      replaceQuery({ point: null, shot: null });
    } else {
      setList(target.list ?? null);
      setListOpen(false);
      setStageClosed(false);
      setOpened((n) => n + 1);
      replaceQuery({ point: target.pointId, shot: target.shotId });
    }
  }, []);
  const close = useCallback(() => {
    setList(null);
    setListOpen(false);
    replaceQuery({ point: null, shot: null });
  }, []);

  // What the person chose in each section stays while they compare players.
  const [focus, setFocus] = useState<Partial<Record<SectionId, string>>>({});
  const onFocus = useCallback((id: SectionId, part: string | null) => setFocus((before) => ({ ...before, [id]: part ?? undefined })), []);
  const [nowShot, setNowShot] = useState<string | null | undefined>(undefined);
  /** The stage lies over the page (see `useBig`). */
  const [spread, setSpread] = useState(false);
  const settled = useSettled(active, 160);
  const shown = focus[active ?? "flow"] === undefined ? settled : active;
  /** The opening point plays by itself once; coming back to it leaves it at its start. */
  const [introSeen, setIntroSeen] = useState(false);
  const watching = urlPoint === null ? null : (page.points.find(({ id }) => id === urlPoint) ?? null);
  const scene = useMemo((): StageContent | null => {
    if (!selected || !shown) return null;
    if (isShotSection(shown)) {
      const shots = sectionScene(page, selected, shown, focus[shown] ?? null);
      return shots && { kind: "shots", scene: shots };
    }
    const study = shown === "form" ? formStudy(page, selected, focus.form ?? null) : null;
    return study && { kind: "form", scene: formScene(study) };
  }, [page, selected, shown, focus]);
  const content = useMemo((): StageContent | null => {
    if (watching) return { kind: "replay", id: `point:${watching.id}`, turn: opened, point: watching, shotId: urlShot, title: `ポイント ${watching.index}`, play: true, closable: true };
    if (scene) return scene;
    const opening = openingPoint(page, selected);
    return opening && { kind: "replay", id: `opening:${opening.point.id}`, turn: 0, point: opening.point, shotId: null, title: opening.title, play: !introSeen, closable: false };
  }, [watching, opened, urlShot, scene, page, selected, introSeen]);
  if (scene !== null && !introSeen) setIntroSeen(true);

  return (
    <div ref={setFrame} className="match-frame [overflow-anchor:none]" data-stage-closed={stageClosed ? "" : undefined}>
      <h1 className="sr-only">{page.match.title}</h1>
      <TopBar page={page} selected={selected} onSelect={choose} inert={spread} />
      <div className="wide:grid wide:grid-cols-[minmax(0,1fr)_var(--panel-w)]">
        <div id="stage" className={cn("sticky top-(--bar-h) h-(--stage-h) overflow-hidden border-b bg-background wide:h-[calc(100svh-var(--bar-h))] wide:border-b-0", spread ? "z-40" : "z-20")}>
          {content === null ? (
            <p className="grid h-full place-items-center px-6 text-center text-sm text-muted-foreground">この試合には、3Dで見せられるポイントがありません。</p>
          ) : (
            <Stage page={page} player={selected} content={content} spread={spread} onSpread={setSpread} onClose={close} onShot={setNowShot}
              onReplay={(shot) => open({ kind: "point", pointId: shot.pointId, shotId: shot.shotId })}
              onFormShot={(key, shotId) => setFocus((before) => ({ ...before, form: changeFormChoice(before.form ?? null, { [key]: shotId }) }))} />
          )}
        </div>
        <div className="relative min-w-0 wide:border-l" inert={spread}>
          {selected && <SectionChips ref={chips} active={active} onJump={jump} stageClosed={stageClosed} onStage={() => setStageClosed((closed) => !closed)} />}
          <div className="flex flex-col gap-8 px-4 pt-4 pb-[max(4rem,20svh)] sm:px-6 wide:px-5">
            {page.players.length === 0 ? (
              <p role="status" className="rounded-2xl border border-dashed p-6 text-sm text-muted-foreground">
                この試合は選手を特定できていないため、選手ごとの振り返りを表示できません。
              </p>
            ) : selection.state === "resolving" ? (
              <div role="status" className="flex flex-col gap-3">
                <span className="sr-only">前回選んだ選手を確認しています…</span>
                <Skeleton className="h-24 w-full rounded-2xl" />
                <Skeleton className="h-64 w-full rounded-2xl" />
              </div>
            ) : selection.state === "choosing" ? (
              <PlayerChooser page={page} reason={selection.reason} onChoose={choose} />
            ) : (
              <>
                {!chosen && fromMemory === selected!.id && (
                  <p role="status" className="-mb-4 text-xs text-muted-foreground">前回選んだ{selected!.name}を表示しています。上のボタンで切り替えられます。</p>
                )}
                <motion.div
                  key={selected!.id}
                  className="flex flex-col gap-11"
                  initial={chosen && !reduceMotion ? { opacity: 0.35 } : false}
                  animate={{ opacity: 1 }}
                  transition={{ duration: 0.18, ease: "easeOut" }}
                  data-player-view={selected!.id}
                >
                  <Insights insights={page.byPlayer[selected!.id].insights} player={selected!} open={open} jump={jump} />
                  {ANALYSIS_SECTIONS.map(({ id }) => (
                    <SectionSlot key={id} id={id} page={page} player={selected!} open={open} focus={focus[id] ?? null} onFocus={onFocus} hold={hold} />
                  ))}
                </motion.div>
              </>
            )}
            <DataNotes page={page} player={selected} />
            {page.match.isDemo && <DemoBanner />}
          </div>
        </div>
      </div>
      <PointPanel page={page} container={frame} covered={spread} view={{ point: urlPoint === null ? null : { id: urlPoint, shotId: urlShot }, list, listOpen }}
        nowShotId={nowShot} onOpen={open} onClose={close} />
    </div>
  );
}
