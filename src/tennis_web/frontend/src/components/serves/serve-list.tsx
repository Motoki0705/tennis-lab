import { ArrowUpRight } from "lucide-react";
import { MatchLink } from "@/components/match/match-link";

import { SERVE_COURSE_LABEL } from "@/lib/format";
import { matchPath } from "@/lib/navigation/analysis-tabs";
import type { ServeAnalysisItem } from "@/lib/viz3d/adapters";
import { SERVE_OUTCOME_LABEL, SERVE_SIDE_LABEL } from "@/lib/viz3d/serves";

export function pointPath(matchId: string, pointId: string): string {
  return `${matchPath(matchId, "points")}?point=${encodeURIComponent(pointId)}`;
}

export function ServeList({ serves, matchId }: { serves: readonly ServeAnalysisItem[]; matchId: string }) {
  return (
    <ul className="divide-y border-t">
      {serves.map(({ id, point, label, numberEstimate, serveSide, outcome, practicalCourse, trajectoryMissingReason }) => (
        <li key={id} className="flex flex-wrap items-center justify-between gap-2 px-2 py-2.5 sm:px-3">
          <div className="min-w-0">
            <p className="text-sm font-medium">{label}</p>
            {numberEstimate && <p className="text-xs text-muted-foreground">{numberEstimate}</p>}
            <p className="text-xs text-muted-foreground break-words">
              {serveSide === null ? "サイド不明" : SERVE_SIDE_LABEL[serveSide]} ・ {outcome === null ? "勝敗未確定" : SERVE_OUTCOME_LABEL[outcome]}
              {practicalCourse && ` ・ ${SERVE_COURSE_LABEL[practicalCourse]}`}
              {trajectoryMissingReason && ` ・ 軌道なし（${trajectoryMissingReason}）`}
            </p>
          </div>
          {point ? (
            <MatchLink
              href={pointPath(matchId, point.pointId)}
              prefetch={false}
              aria-label={`${label}のポイントを開く`}
              className="inline-flex min-h-8 items-center gap-1 rounded-md px-2 text-xs font-medium text-primary hover:bg-muted"
            >
              {point.hasVideo ? "映像を見る" : "ポイントを開く"}<ArrowUpRight aria-hidden className="size-3.5" />
            </MatchLink>
          ) : <span className="text-xs text-muted-foreground">対応するポイント不明</span>}
        </li>
      ))}
    </ul>
  );
}
