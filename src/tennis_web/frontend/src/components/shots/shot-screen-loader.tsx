import "server-only";

import { Suspense, type ComponentType, type ReactNode } from "react";

import { renderMatchAnalysis } from "@/components/match/render-match";
import { Skeleton } from "@/components/ui/skeleton";
import { checkRowsAgainstCells, shotMetricTable, type ShotAnalysis } from "@/lib/contract/shot-analysis";
import type { MatchDetail } from "@/lib/contract/types";
import { getShotAnalysis } from "@/lib/data/shots";
import type { ShotScreenData } from "./shot-screen";

/**
 * Loads the shot rows and the `shot.*` cells of a match for a shot screen and
 * checks that they agree. A generation without shot analysis says so instead
 * of drawing empty charts.
 */
export function ShotScreenLoader({ params, screen, children }: {
  params: Promise<{ matchId: string }>;
  screen: ComponentType<ShotScreenData>;
  children: ReactNode;
}) {
  return renderMatchAnalysis(params, "shots", getShotAnalysis, (match, analysis) => (
    <div className="flex flex-col gap-6">
      {children}
      <ShotContent match={match} analysis={analysis} screen={screen} />
    </div>
  ));
}

function ShotContent({ match, analysis, screen: Screen }: {
  match: MatchDetail;
  analysis: ShotAnalysis;
  screen: ComponentType<ShotScreenData>;
}) {
  const table = shotMetricTable(match);
  if (table === null) {
    return (
      <div className="rounded-2xl border border-dashed bg-card p-6 text-sm text-muted-foreground">
        <p className="font-medium text-foreground">この試合では、ショットの種類別・エリア別の集計がまだ作られていません。</p>
        <p className="mt-1">集計を作り直すと表示されます。ほかのタブはこれまでどおり使えます。</p>
      </div>
    );
  }
  const pointIndex = Object.fromEntries(match.points.map((p) => [p.id, p.index]));
  const unlinked = analysis.shots.find((s) => s.pointId !== null && !(s.pointId in pointIndex));
  if (unlinked) throw new Error(`Shot ${unlinked.id} refers to point ${unlinked.pointId}, which match ${match.id} does not list.`);
  checkRowsAgainstCells(table, analysis.shots);
  const data: ShotScreenData = {
    matchId: match.id,
    sides: match.sides,
    table,
    shots: analysis.shots,
    coverage: analysis.coverage,
    pointIndex,
    playerNames: Object.fromEntries(match.players.map((p) => [p.id, p.displayName])),
  };
  return (
    <Suspense fallback={<Skeleton className="h-[40rem] w-full rounded-2xl" />}>
      <Screen {...data} />
    </Suspense>
  );
}
