import "server-only";

import type { ReactNode } from "react";

import { BackendFailure } from "@/lib/data/backend";
import { BackendFeedback } from "./backend-feedback";

export async function withBackendFeedback(load: () => Promise<ReactNode>): Promise<ReactNode> {
  try {
    return await load();
  } catch (error) {
    if (!(error instanceof BackendFailure)) throw error;
    return <BackendFeedback issue={error.issue} />;
  }
}
