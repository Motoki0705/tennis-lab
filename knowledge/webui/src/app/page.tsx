import { ResearchExplorer } from "@/components/ResearchExplorer";
import { getGraph } from "@/lib/nodes";
import { parseLocation } from "@/lib/url-state";

export const dynamic = "force-dynamic";

export default async function Page({
  searchParams,
}: {
  searchParams: Record<string, string | string[] | undefined>;
}) {
  const query = new URLSearchParams();
  for (const [key, value] of Object.entries(searchParams))
    for (const item of [value ?? []].flat()) query.append(key, item);
  return <ResearchExplorer graph={await getGraph()} initialLocation={parseLocation(query.toString())} />;
}
