import { currentAccess } from "@/lib/auth/access";
import { authRequired } from "@/lib/data/settings";

const headers = { "Cache-Control": "private, no-store" };

export async function GET() {
  if (!authRequired()) return new Response(null, { status: 404, headers });
  const { status } = await currentAccess();
  const result = status === "approved" ? 204 : status === "signed-out" ? 401 : 403;
  return new Response(null, { status: result, headers });
}
