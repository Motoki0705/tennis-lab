import "server-only";

import { accountIdentity, currentAccess } from "@/lib/auth/access";
import type { ServerIdentity } from "@/lib/auth/token";

import { BackendFailure } from "./backend";
import type { MotionRead } from "./motion";
import { authRequired, dataSourceKind } from "./settings";

const PRIVATE = "private, no-store";

/**
 * Answers a motion route after checking the account. The page sends its
 * statistics `generation`; a motion of another one answers 409, like a stale
 * page.
 */
export async function motionResponse<T>(
  request: Request, read: (identity: ServerIdentity | null, query: URLSearchParams, generation: string) => Promise<MotionRead<T> | { status: 400 }>,
): Promise<Response> {
  const refuse = (status: number) => new Response(null, { status, headers: { "Cache-Control": PRIVATE } });
  const query = new URL(request.url).searchParams;
  const generation = query.get("generation");
  if (!generation) return refuse(400);
  try {
    let identity = null;
    if (dataSourceKind() === "api" || authRequired()) {
      const access = await currentAccess();
      if (access.status !== "approved") return refuse(access.status === "signed-out" || access.status === "expired" ? 401 : 403);
      identity = accountIdentity(access);
    }
    const result = await read(identity, query, generation);
    if ("status" in result) return refuse(result.status);
    return Response.json(result.motion, { headers: { "Cache-Control": PRIVATE } });
  } catch (error) {
    if (!(error instanceof BackendFailure)) throw error;
    return refuse(error.issue === "stale" ? 409 : error.issue === "unavailable" ? 503 : 502);
  }
}
