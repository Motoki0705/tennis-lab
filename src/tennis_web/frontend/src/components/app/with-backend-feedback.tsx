import "server-only";

import type { ReactNode } from "react";

import { BackendFailure } from "@/lib/data/backend";
import { BackendFeedback } from "./backend-feedback";

/** `brief`: only a sentence, where the screen beside it says the same and offers to retry. */
export async function withBackendFeedback(load: () => Promise<ReactNode>, { brief = false } = {}): Promise<ReactNode> {
  try {
    return await load();
  } catch (error) {
    if (!(error instanceof BackendFailure)) throw error;
    return <BackendFeedback issue={error.issue} brief={brief} />;
  }
}
