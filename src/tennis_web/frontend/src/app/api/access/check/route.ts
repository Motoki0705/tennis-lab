import { currentAccess } from "@/lib/auth/access";
import { BackendFailure } from "@/lib/data/backend";
import { authRequired } from "@/lib/data/settings";

const headers = { "Cache-Control": "private, no-store" };

export async function GET() {
  if (!authRequired()) return new Response(null, { status: 404, headers });
  try {
    const { status } = await currentAccess();
    const result = status === "approved" ? 204 : status === "signed-out" ? 401 : 403;
    return new Response(null, { status: result, headers });
  } catch (error) {
    if (!(error instanceof BackendFailure)) throw error;
    return new Response(null, { status: error.issue === "unavailable" ? 503 : 502, headers });
  }
}
