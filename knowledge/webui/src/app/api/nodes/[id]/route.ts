import { getNodeDetail } from "@/lib/nodes";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

/** Node IDs as the node format defines them; anything else is rejected before loading. */
const NODE_ID = /^(run|group)-[a-z0-9-]+$/;

export async function GET(_request: Request, { params }: { params: { id: string } }) {
  if (!NODE_ID.test(params.id))
    return Response.json({ ok: false, error: "不正なノードIDです。" }, { status: 400 });
  try {
    const detail = await getNodeDetail(params.id);
    if (!detail)
      return Response.json({ ok: false, error: `ノード ${params.id} が見つかりません。` }, { status: 404 });
    return Response.json({ ok: true, detail }, { headers: { "Cache-Control": "no-store" } });
  } catch (error) {
    return Response.json(
      { ok: false, error: error instanceof Error ? error.message : String(error) },
      { status: 500 },
    );
  }
}
