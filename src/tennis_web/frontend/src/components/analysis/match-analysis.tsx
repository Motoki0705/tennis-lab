"use client";

import { motion, useReducedMotion } from "motion/react";
import { useSearchParams } from "next/navigation";
import { useCallback, useEffect, useLayoutEffect, useRef, useState, useSyncExternalStore, type ComponentType } from "react";

import { DemoBanner } from "@/components/match/demo-banner";
import { Skeleton } from "@/components/ui/skeleton";
import type { AnalysisPage } from "@/lib/analysis/page-model";
import { nameToRemember, queryWith, REMEMBERED_PLAYER_KEY, resolveSelection, type PlayerCard } from "@/lib/analysis/players";
import {
  ANALYSIS_SECTIONS, IMPLEMENTED_SECTIONS, isUpcoming, sectionAnchor, type ImplementedSectionId, type UpcomingSectionId,
} from "@/lib/analysis/sections";
import { DataNotes } from "./data-notes";
import type { DrawerList, DrawerTarget, OpenDrawer } from "./drawer-state";
import { FormSection } from "./form-section";
import { FormationSection } from "./formation-section";
import { GameFlow } from "./game-flow";
import { Insights } from "./insights";
import { KeyNumbers } from "./key-numbers";
import { Losses } from "./losses";
import { MatchHeader } from "./match-header";
import { PlacementSection } from "./placement-section";
import { PlayerBar } from "./player-bar";
import { PlayerChooser } from "./player-chooser";
import { PointDrawer } from "./point-drawer";
import { PointsSection } from "./points-section";
import { PressureSection } from "./pressure-section";
import { ServeSection } from "./serve-section";
import { ShotGrid } from "./shot-grid";

export interface SectionProps {
  page: AnalysisPage;
  player: PlayerCard;
  open: OpenDrawer;
}

/** The component of each implemented section. */
export const SECTION_VIEWS: Record<ImplementedSectionId, ComponentType<SectionProps>> = {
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

/**
 * Insertion points of the sections other tasks build. Each renders nothing
 * until it gets a component here and in `SECTION_VIEWS`, and loses its
 * `upcoming` flag in the registry.
 */
export const UPCOMING_SLOTS: Record<UpcomingSectionId, null> = {};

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
 * Updates the query in place. The player and the drawer replace the current
 * history entry: switching is a view of the same page, so Back leaves the
 * match instead of stepping through players, and every history step on a
 * match page re-checks access with a full reload (`MatchHistoryGuard`).
 */
function replaceQuery(updates: Readonly<Record<string, string | null>>) {
  const query = queryWith(window.location.search, updates);
  window.history.replaceState(null, "", `${window.location.pathname}${query}${window.location.hash}`);
}

/** The implemented section whose top has passed below the bar. */
function useActiveSection(enabled: boolean, barHeight: number): ImplementedSectionId | null {
  const [active, setActive] = useState<ImplementedSectionId | null>(null);
  useEffect(() => {
    if (!enabled) return;
    let frame = 0;
    const update = () => {
      frame = 0;
      let current: ImplementedSectionId | null = null;
      for (const { id } of IMPLEMENTED_SECTIONS) {
        const element = document.getElementById(sectionAnchor(id));
        if (element && element.getBoundingClientRect().top <= barHeight + 32) current = id;
      }
      setActive(current ?? IMPLEMENTED_SECTIONS[0].id);
    };
    const schedule = () => {
      if (frame === 0) frame = requestAnimationFrame(update);
    };
    update();
    window.addEventListener("scroll", schedule, { passive: true });
    window.addEventListener("resize", schedule);
    return () => {
      cancelAnimationFrame(frame);
      window.removeEventListener("scroll", schedule);
      window.removeEventListener("resize", schedule);
    };
  }, [enabled, barHeight]);
  return active;
}

export function MatchAnalysis({ page, protectedContent }: { page: AnalysisPage; protectedContent: boolean }) {
  const params = useSearchParams();
  const remembered = useRememberedName();
  const selection = resolveSelection(page.players, params.get("player"), remembered);
  const selectedId = selection.state === "selected" ? selection.playerId : null;
  const selected = page.players.find(({ id }) => id === selectedId) ?? null;
  const reduceMotion = useReducedMotion();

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
  const bar = useRef<HTMLDivElement>(null);
  const [barHeight, setBarHeight] = useState(0);
  const hasBar = selected !== null;
  useLayoutEffect(() => {
    const element = bar.current;
    if (!hasBar || !element) return;
    const observer = new ResizeObserver(() => setBarHeight(element.getBoundingClientRect().height));
    observer.observe(element);
    return () => observer.disconnect();
  }, [hasBar]);
  useLayoutEffect(() => {
    const saved = anchor.current;
    anchor.current = null;
    const element = saved && document.getElementById(saved.id);
    if (!saved || !element) return;
    const shift = element.getBoundingClientRect().top - saved.top;
    if (Math.abs(shift) >= 1) window.scrollBy({ top: shift, behavior: "instant" });
  }, [selectedId]);

  const choose = useCallback((playerId: string) => {
    const card = page.players.find(({ id }) => id === playerId);
    if (!card) throw new Error(`Player ${playerId} is not in this match.`);
    const barBottom = bar.current?.getBoundingClientRect().bottom ?? 0;
    const sections = [...document.querySelectorAll<HTMLElement>("[data-analysis-section]")];
    const inView = sections.find((element) => element.getBoundingClientRect().bottom > barBottom);
    anchor.current = inView ? { id: inView.id, top: inView.getBoundingClientRect().top } : null;
    remember(card);
    setChosen(true);
    replaceQuery({ player: playerId });
  }, [page.players]);

  const jump = useCallback((id: ImplementedSectionId) => {
    const element = document.getElementById(sectionAnchor(id));
    element?.scrollIntoView({ behavior: reduceMotion ? "instant" : "smooth", block: "start" });
    element?.querySelector<HTMLElement>("h2")?.focus({ preventScroll: true });
  }, [reduceMotion]);
  const activeSection = useActiveSection(selected !== null, barHeight);

  // Drawer: the point and shot live in the URL, a list only while it is open.
  const [list, setList] = useState<DrawerList | null>(null);
  const [listOpen, setListOpen] = useState(false);
  const urlPoint = params.get("point");
  const open = useCallback<OpenDrawer>((target: DrawerTarget) => {
    if (target.kind === "list") {
      setList(target.list);
      setListOpen(true);
      replaceQuery({ point: null, shot: null });
    } else {
      setList(target.list ?? null);
      setListOpen(false);
      replaceQuery({ point: target.pointId, shot: target.shotId });
    }
  }, []);
  const close = useCallback(() => {
    setList(null);
    setListOpen(false);
    replaceQuery({ point: null, shot: null });
  }, []);

  return (
    <div className="flex flex-col gap-6 [overflow-anchor:none]" style={{ "--analysis-bar-h": `${barHeight}px` } as React.CSSProperties}>
      {page.match.isDemo && <DemoBanner />}
      <MatchHeader page={page} selected={selected} />
      {page.players.length === 0 ? (
        <p role="status" className="rounded-2xl border border-dashed bg-card p-6 text-sm text-muted-foreground">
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
          <PlayerBar ref={bar} players={page.players} selected={selected!} onSelect={choose} activeSection={activeSection} onJump={jump} />
          {!chosen && fromMemory === selected!.id && (
            <p role="status" className="-mt-3 text-xs text-muted-foreground">前回選んだ{selected!.name}を表示しています。上のボタンで切り替えられます。</p>
          )}
          <motion.div
            key={selected!.id}
            className="flex flex-col gap-10"
            initial={reduceMotion ? false : { opacity: 0.35 }}
            animate={{ opacity: 1 }}
            transition={{ duration: 0.18, ease: "easeOut" }}
            data-player-view={selected!.id}
          >
            <Insights insights={page.byPlayer[selected!.id].insights} player={selected!} open={open} jump={jump} />
            {ANALYSIS_SECTIONS.map((section) => {
              // An upcoming section keeps its place in the registry and renders nothing (`UPCOMING_SLOTS`).
              if (isUpcoming(section)) return null;
              const View = SECTION_VIEWS[(section as Extract<typeof section, { chip: string }>).id];
              return <View key={section.id} page={page} player={selected!} open={open} />;
            })}
          </motion.div>
        </>
      )}
      <DataNotes page={page} player={selected} />
      <PointDrawer
        page={page}
        view={{ point: urlPoint === null ? null : { id: urlPoint, shotId: params.get("shot") }, list, listOpen }}
        protectedContent={protectedContent}
        onOpen={open}
        onClose={close}
      />
    </div>
  );
}
