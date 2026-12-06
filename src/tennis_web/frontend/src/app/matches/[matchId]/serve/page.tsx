import type { Metadata } from "next";

import { ServeScreen, type ServeRowsByTeam } from "@/components/serves/serve-screen";
import { loadMatch } from "@/lib/data/load-match";
import { loadServeAnalysis } from "@/lib/data/serves";
import { authRequired } from "@/lib/data/settings";
import { serveItem, sideLabelsOf } from "@/lib/viz3d/adapters";

export async function generateMetadata({ params }: PageProps<"/matches/[matchId]/serve">): Promise<Metadata> {
  if (authRequired()) return { title: "サーブ分析" };
  const match = await loadMatch(params);
  return { title: `${match.title} サーブ分析` };
}

export default async function ServePage({ params }: PageProps<"/matches/[matchId]/serve">) {
  const match = await loadMatch(params);
  const { rows, metrics } = await loadServeAnalysis(match);
  const points = new Map(match.points.map((point) => [point.id, point]));
  const serves: ServeRowsByTeam = { A: [], B: [], unknown: [] };
  for (const row of rows) {
    serves[row.serverTeam ?? "unknown"].push(serveItem(row, points.get(row.pointId ?? "") ?? null));
  }
  return (
    <ServeScreen matchId={match.id} sideLabels={sideLabelsOf(match.sides)} serves={serves} metrics={metrics} />
  );
}
