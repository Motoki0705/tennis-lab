/**
 * The two pairs as the 3D parts know them. Pair A plays from y < 0 in the
 * court frame (`coords.ts`). The parts own this type; mapping the API's side
 * ids onto it happens in the adapters that feed the parts.
 */
export type CourtSide = "A" | "B";

export const COURT_SIDES: readonly CourtSide[] = ["A", "B"];
