import { isStroke } from "@/lib/contract/motion";
import { readShotMotions } from "@/lib/data/motion";
import { motionResponse } from "@/lib/data/motion-route";

/** One player's swings of one stroke, read when the form comparison shows them. */
export async function GET(request: Request, ctx: RouteContext<"/api/matches/[matchId]/shot-motions">) {
  const { matchId } = await ctx.params;
  return motionResponse(request, async (identity, query, generation) => {
    const playerId = query.get("playerId");
    const stroke = query.get("stroke");
    if (!playerId || !isStroke(stroke)) return { status: 400 };
    return readShotMotions(identity, matchId, playerId, stroke, generation);
  });
}
