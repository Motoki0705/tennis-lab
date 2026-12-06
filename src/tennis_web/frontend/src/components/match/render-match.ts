import "server-only";

import type { ReactNode } from "react";

import { withBackendFeedback } from "@/components/app/with-backend-feedback";
import type { MatchDetail } from "@/lib/contract/types";
import type { MatchDetailView } from "@/lib/data";
import { loadMatch } from "@/lib/data/load-match";

export function renderMatch(params: Promise<{ matchId: string }>, view: MatchDetailView, render: (match: MatchDetail) => ReactNode) {
  return withBackendFeedback(async () => render(await loadMatch(params, view)));
}
