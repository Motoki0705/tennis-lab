import { accountIdentity, currentAccess } from "@/lib/auth/access";
import { backend, BackendFailure, readBackend } from "@/lib/data/backend";
import { dataSourceKind } from "@/lib/data/settings";

const headers = { "Cache-Control": "private, no-store" };

export async function GET(request: Request, ctx: RouteContext<"/api/matches/[matchId]/points/[pointId]/media">) {
  if (dataSourceKind() !== "api") return new Response(null, { status: 404, headers });
  try {
    const access = await currentAccess();
    if (access.status !== "approved") {
      const status = access.status === "signed-out" || access.status === "expired" ? 401 : 403;
      return new Response(null, { status, headers });
    }
    const estimationMode = new URL(request.url).searchParams.get("estimationMode") ?? "best_estimate";
    if (estimationMode !== "best_estimate" && estimationMode !== "strict") return new Response(null, { status: 400, headers });
    const { matchId: id, pointId: point_id } = await ctx.params;
    const result = await backend(accountIdentity(access)).GET("/v0/matches/{id}/points/{point_id}/media", {
      params: { path: { id, point_id }, query: { estimationMode } },
    });
    const { status } = result.response;
    if (status === 401 || status === 403 || status === 404) return new Response(null, { status, headers });
    const { videoAvailable, url, expiresAt, source } = readBackend(result);
    return Response.json({ videoAvailable, url, expiresAt, source }, { headers });
  } catch (error) {
    if (!(error instanceof BackendFailure)) throw error;
    const status = error.issue === "stale" ? 409 : error.issue === "unavailable" ? 503 : 502;
    return new Response(null, { status, headers });
  }
}
