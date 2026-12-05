/**
 * Point outcome from the subject's side as trajectory colour groups. Slots 3
 * and 4 (slots 1 and 2 are the pairs); unresolved is neutral and dashed so it
 * never relies on colour alone.
 */
import { NEUTRAL, SLOT } from "./palette";
import type { TrajectoryCategory } from "./trajectories";

export type OutcomeCategoryId = "won" | "lost" | "unresolved";

export const OUTCOME_CATEGORIES: readonly (TrajectoryCategory & { id: OutcomeCategoryId })[] = [
  { id: "won", label: "得点したポイント", color: SLOT.aqua },
  { id: "lost", label: "失点したポイント", color: SLOT.yellow },
  { id: "unresolved", label: "勝敗が未確定", color: NEUTRAL, dashed: true },
];
