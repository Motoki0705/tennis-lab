"use client";

import { useRef, type KeyboardEvent } from "react";

/** Arrow keys and Home/End, as steps through a radio group; null for other keys. */
const STEP: Record<string, "previous" | "next" | "first" | "last"> = {
  ArrowUp: "previous",
  ArrowLeft: "previous",
  ArrowDown: "next",
  ArrowRight: "next",
  Home: "first",
  End: "last",
};

/**
 * Keyboard behaviour of a radio group made of buttons: only the checked radio
 * is in the tab order, and arrow keys (wrapping), Home and End move the choice
 * and the focus together. Returns the props for the radio of each value.
 */
export function useRovingRadios<T extends string>(values: readonly T[], value: T | null, onChange: (v: T) => void) {
  const radios = useRef(new Map<T, HTMLElement>());
  const onKeyDown = (current: T) => (event: KeyboardEvent<HTMLElement>) => {
    const step = STEP[event.key];
    if (step === undefined) return;
    event.preventDefault();
    const i = values.indexOf(current);
    const at = { previous: i - 1, next: i + 1, first: 0, last: values.length - 1 }[step];
    const next = values[(at + values.length) % values.length];
    if (next !== value) onChange(next);
    radios.current.get(next)?.focus();
  };
  return (v: T) => ({
    role: "radio" as const,
    "aria-checked": v === value,
    tabIndex: v === (value ?? values[0]) ? 0 : -1,
    onClick: () => onChange(v),
    onKeyDown: onKeyDown(v),
    ref: (el: HTMLElement | null) => {
      if (el) radios.current.set(v, el);
      else radios.current.delete(v);
    },
  });
}

/** Focus ring of a radio, kept apart from how the checked radio looks. */
export const RADIO_FOCUS = "outline-none focus-visible:ring-[3px] focus-visible:ring-ring/60 focus-visible:ring-offset-1";
