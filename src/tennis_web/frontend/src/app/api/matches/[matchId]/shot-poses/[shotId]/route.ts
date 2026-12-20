import { accountIdentity, currentAccess } from "@/lib/auth/access";
import { BackendFailure } from "@/lib/data/backend";
import { authRequired, dataSourceKind } from "@/lib/data/settings";
import { readShotPoseDetail } from "@/lib/data/shot-poses";

const headers = { "Cache-Control": "private, no-store" };

/**
 * One shot's pose for the match page's 3D comparison, read only when the
 * comparison is opened. `generation` is the page's: a pose of another one
 * answers 409, like a stale page.
 */
export async function GET(request: Request, ctx: RouteContext<"/api/matches/[matchId]/shot-poses/[shotId]">) {
  const generation = new URL(request.url).searchParams.get("generation");
  if (!generation) return new Response(null, { status: 400, headers });
  try {
    let identity = null;
    if (dataSourceKind() === "api" || authRequired()) {
      const access = await currentAccess();
      if (access.status !== "approved") {
        const status = access.status === "signed-out" || access.status === "expired" ? 401 : 403;
        return new Response(null, { status, headers });
      }
      identity = accountIdentity(access);
    }
    const { matchId, shotId } = await ctx.params;
    const result = await readShotPoseDetail(identity, matchId, shotId, generation);
    if ("status" in result) return new Response(null, { status: result.status, headers });
    return Response.json(result.detail, { headers });
  } catch (error) {
    if (!(error instanceof BackendFailure)) throw error;
    const status = error.issue === "stale" ? 409 : error.issue === "unavailable" ? 503 : 502;
    return new Response(null, { status, headers });
  }
}
