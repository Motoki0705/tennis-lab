import "server-only";

import { notFound } from "next/navigation";

import type { MatchDetail } from "@/lib/contract/types";
import { getMatch } from "./index";

export async function loadMatch(params: Promise<{ matchId: string }>): Promise<MatchDetail> {
  const { matchId } = await params;
  const match = await getMatch(matchId);
  if (!match) notFound();
  return match;
}
