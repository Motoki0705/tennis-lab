"use client";

import { useSyncExternalStore } from "react";

const REDUCED_MOTION = "(prefers-reduced-motion: reduce)";
const COARSE_POINTER = "(pointer: coarse)";

function subscriber(query: string) {
  return (onChange: () => void) => {
    const media = window.matchMedia(query);
    media.addEventListener("change", onChange);
    return () => media.removeEventListener("change", onChange);
  };
}

const subscribeReducedMotion = subscriber(REDUCED_MOTION);
const subscribeCoarsePointer = subscriber(COARSE_POINTER);

/** The OS "reduce motion" setting. The server render assumes motion is reduced. */
export function useReducedMotion(): boolean {
  return useSyncExternalStore(subscribeReducedMotion, () => window.matchMedia(REDUCED_MOTION).matches, () => true);
}

const subscribeNever = () => () => {};

/** Whether the browser fills the screen with a part of a page; an iPhone does not. */
export function useCanFillScreen(): boolean {
  return useSyncExternalStore(subscribeNever, () => document.fullscreenEnabled === true, () => false);
}

/** A touch screen as the main pointer: orbiting waits for an explicit switch so the page scrolls. */
export function useCoarsePointer(): boolean {
  return useSyncExternalStore(subscribeCoarsePointer, () => window.matchMedia(COARSE_POINTER).matches, () => false);
}
