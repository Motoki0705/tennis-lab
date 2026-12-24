"use client";

import { type RefObject, useCallback, useEffect, useRef, useState } from "react";

import { ANALYSIS_SECTIONS, type SectionId, sectionAnchor } from "@/lib/analysis/sections";

/** The reader is on the section that covers this share of the text's height below the chips. */
const READING_LINE = 0.3;
/** How far the text may move before a section that was jumped to or touched loses its hold, in pixels. */
const HOLD = 48;

/**
 * The section the reader is on, which the stage shows. Scrolling moves it with
 * a reading line. A section that was jumped to or touched holds it, although a
 * neighbour may cover the line, until the text is scrolled on.
 */
export function useActiveSection(enabled: boolean, chips: RefObject<HTMLElement | null>): {
  active: SectionId | null;
  /** Holds a section: at its place now, or at the top of the text when it is jumped to. */
  hold: (id: SectionId, at: "here" | "top") => void;
} {
  const [active, setActive] = useState<SectionId | null>(null);
  const held = useRef<{ id: SectionId; top: number; reached: boolean } | null>(null);

  const hold = useCallback((id: SectionId, at: "here" | "top") => {
    const element = document.getElementById(sectionAnchor(id));
    if (!element) return;
    const top = element.getBoundingClientRect().top;
    held.current = at === "here" ? { id, top, reached: true } : { id, top: parseFloat(getComputedStyle(element).scrollMarginTop) || 0, reached: false };
    setActive(id);
  }, []);

  useEffect(() => {
    if (!enabled) return;
    const atEnd = () => window.scrollY + window.innerHeight >= document.documentElement.scrollHeight - 2;
    let frame = 0;
    const update = () => {
      frame = 0;
      const top = (id: SectionId) => document.getElementById(sectionAnchor(id))?.getBoundingClientRect().top ?? null;
      const holding = held.current;
      if (holding) {
        const at = top(holding.id);
        const off = at === null ? Infinity : at - holding.top;
        if (Math.abs(off) <= HOLD) holding.reached = true;
        else if (holding.reached) held.current = null;
        // The text ends before the section gets to the top: it has arrived where it is.
        else if (at !== null && off > 0 && atEnd()) held.current = { id: holding.id, top: at, reached: true };
        if (held.current) return setActive(holding.id);
      }
      const edge = Math.max(0, chips.current?.getBoundingClientRect().bottom ?? 0);
      const line = edge + (window.innerHeight - edge) * READING_LINE;
      let current: SectionId = ANALYSIS_SECTIONS[0].id;
      for (const { id } of ANALYSIS_SECTIONS) {
        const at = top(id);
        if (at !== null && at <= line) current = id;
      }
      setActive(current);
    };
    const schedule = () => {
      if (frame === 0) frame = requestAnimationFrame(update);
    };
    // Scrolling by hand ends a jump that is still on its way.
    const release = () => {
      if (held.current && !held.current.reached) held.current = null;
    };
    update();
    window.addEventListener("scroll", schedule, { passive: true });
    window.addEventListener("resize", schedule);
    window.addEventListener("wheel", release, { passive: true });
    window.addEventListener("touchmove", release, { passive: true });
    window.addEventListener("keydown", release);
    return () => {
      cancelAnimationFrame(frame);
      window.removeEventListener("scroll", schedule);
      window.removeEventListener("resize", schedule);
      window.removeEventListener("wheel", release);
      window.removeEventListener("touchmove", release);
      window.removeEventListener("keydown", release);
    };
  }, [enabled, chips]);
  return { active, hold };
}
