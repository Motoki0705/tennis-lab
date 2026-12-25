/**
 * Colours of the 3D stage. The stage shares the page's dark surface, so the
 * court seems to stand in the page; its marks use the page's own series
 * colours. WebGL cannot read CSS variables, so the values are repeated here
 * and `tests/stage.test.ts` keeps them equal to `app/globals.css`.
 *
 * Checked with the dataviz palette validator on the card (#0f171c) and the
 * court (#133740), 2026-12-24: every set passes contrast, colour-vision and
 * normal-vision separation in the order it is used.
 */
import type { DepthZone } from "@/lib/court/geometry";
import type { SideId } from "@/lib/contract/types";
import type { OwnErrorKind } from "@/lib/analysis/point-finish";

export const STAGE = {
  background: "#070b0e",
  court: "#133740",
  runOff: "#0b2028",
  studio: "#13212a",
  line: "#eaf2ef",
  net: "#dfe8e6",
  ball: "#e2ff6b",
  accent: "#e2ff6b",
  /** The second figure of a comparison and its marks, always hollow or see-through. */
  other: "#eaf4ff",
} as const;

/** The pairs, everywhere in the app. */
export const PAIR_COLOR: Record<SideId, string> = { A: "#338ced", B: "#e76624" };

/** How a shot ended. A miss has the same colour in every section. */
export const OUTCOME_COLOR = { success: "#00a888", miss: "#9887ef", unknown: "#7d8d92" } as const;

/** Kinds of own errors, in the order they are listed. */
export const ERROR_COLOR: Record<OwnErrorKind, string> = {
  net_error: "#9887ef", out_long: "#00a888", out_wide: "#d28e05", out_both: "#e24d8b", double_fault: "#0aac23",
};

/** Landing depth from the net to the baseline: one hue, lighter towards the baseline. */
export const DEPTH_COLOR: Record<DepthZone, string> = { short: "#3a8f80", middle: "#1fc0a0", deep: "#a9f5e2" };
