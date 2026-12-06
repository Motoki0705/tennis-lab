"use client";

import { useRef, type KeyboardEvent } from "react";

import { cn } from "@/lib/utils";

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

/** A labelled row of mutually exclusive choices. Set `compact` to omit the visible heading while keeping `aria-label`. */
export function Segmented<T extends string>({
  label,
  value,
  options,
  onChange,
  compact = false,
}: {
  label: string;
  value: T | null;
  options: readonly (readonly [T, React.ReactNode])[];
  onChange: (v: T) => void;
  compact?: boolean;
}) {
  const radio = useRovingRadios(
    options.map(([v]) => v),
    value,
    onChange,
  );
  const group = (
    <div
      role="radiogroup"
      aria-label={label}
      className={cn(
        "flex flex-wrap gap-1 bg-muted p-1",
        compact ? "inline-flex items-center rounded-lg" : "rounded-xl",
      )}
    >
      {options.map(([v, text]) => (
        <button
          key={v}
          type="button"
          {...radio(v)}
          className={cn(
            "flex min-h-11 items-center gap-1.5 transition motion-reduce:transition-none sm:min-h-8",
            RADIO_FOCUS,
            compact
              ? cn(
                  "rounded-md px-2.5 text-xs font-medium",
                  value === v ? "bg-background text-foreground shadow-sm" : "text-muted-foreground hover:text-foreground",
                )
              : cn(
                  "rounded-lg px-3 text-sm",
                  value === v ? "bg-card font-medium shadow-sm" : "text-muted-foreground hover:text-foreground",
                ),
          )}
        >
          {text}
        </button>
      ))}
    </div>
  );
  if (compact) return group;
  return (
    <div className="flex flex-col gap-1.5">
      <span className="text-xs font-medium text-muted-foreground">{label}</span>
      {group}
    </div>
  );
}

/** Reads a search parameter, keeping only allowed values. */
export function parseParam<T extends string>(value: string | null, allowed: readonly T[], fallback: T): T {
  return value !== null && (allowed as readonly string[]).includes(value) ? (value as T) : fallback;
}
