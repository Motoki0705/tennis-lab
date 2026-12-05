import { type NextRequest } from "next/server";

import { handlers } from "@/auth";
import { authRequired } from "@/lib/data/settings";

async function mayHandle(context: RouteContext<"/api/auth/[...nextauth]">) {
  const { nextauth } = await context.params;
  // Session reads and logout go through the app's revocable sessions.
  return authRequired() && !["session", "signout"].includes(nextauth[0]);
}

export async function GET(request: NextRequest, context: RouteContext<"/api/auth/[...nextauth]">) {
  if (!(await mayHandle(context))) return new Response(null, { status: 404 });
  return handlers.GET(request);
}

export async function POST(request: NextRequest, context: RouteContext<"/api/auth/[...nextauth]">) {
  if (!(await mayHandle(context))) return new Response(null, { status: 404 });
  return handlers.POST(request);
}
