import "server-only";

import type { MatchDetail, MatchSummary } from "@/lib/contract/types";
import { demoMatches } from "@/lib/demo/generate";

/**
 * Where the frontend reads match data from. The choice is explicit: an unset
 * or unknown `TENNIS_WEB_DATA_SOURCE` stops the server instead of silently
 * showing demo data in place of real data, or the reverse.
 */
export type DataSourceKind = "demo" | "api";

export function dataSourceKind(): DataSourceKind {
  const value = process.env.TENNIS_WEB_DATA_SOURCE;
  if (value === "demo" || value === "api") return value;
  throw new Error(
    `TENNIS_WEB_DATA_SOURCE must be "demo" or "api" (got ${value === undefined ? "unset" : JSON.stringify(value)}).`,
  );
}

function requireDemo(): void {
  const kind = dataSourceKind();
  if (kind === "api") {
    throw new Error("The API data source is not implemented in the prototype yet.");
  }
}

function summarize(match: MatchDetail): MatchSummary {
  return {
    id: match.id,
    title: match.title,
    playedOn: match.playedOn,
    venue: match.venue,
    sport: match.sport,
    format: match.format,
    sides: match.sides,
    result: match.result,
    coverage: match.coverage,
    source: match.source,
    isDemo: match.isDemo,
  };
}

export async function listMatches(): Promise<MatchSummary[]> {
  requireDemo();
  return demoMatches()
    .map(summarize)
    .sort((a, b) => b.playedOn.localeCompare(a.playedOn));
}

export async function getMatch(id: string): Promise<MatchDetail | null> {
  requireDemo();
  return demoMatches().find((m) => m.id === id) ?? null;
}

export async function listMatchIds(): Promise<string[]> {
  requireDemo();
  return demoMatches().map((m) => m.id);
}
