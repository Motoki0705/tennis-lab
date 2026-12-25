import { readPointMotion } from "@/lib/data/motion";
import { motionResponse } from "@/lib/data/motion-route";

/** The four players and the ball of one point, read when the stage replays it. */
export async function GET(request: Request, ctx: RouteContext<"/api/matches/[matchId]/points/[pointId]/motion">) {
  const { matchId, pointId } = await ctx.params;
  return motionResponse(request, (identity, _query, generation) => readPointMotion(identity, matchId, pointId, generation));
}
