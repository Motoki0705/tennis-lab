import type { AnalysisPage } from "@/lib/analysis/page-model";
import type { PlayerCard } from "@/lib/analysis/players";

/** The one disclosure about the data: how much of the match was confirmed, and what the selected player's sections leave out. */
export function DataNotes({ page, player }: { page: AnalysisPage; player: PlayerCard | null }) {
  const { points, pointsWithWinner, shots, shotsConfirmed } = page.coverage;
  const analysis = player === null ? null : page.byPlayer[player.id];
  const left = analysis === null ? [] : [
    analysis.formation !== null && analysis.formation.unknownArrangement > 0 && `4人の位置がそろわない打球 ${analysis.formation.unknownArrangement}本（配置と打球に含めない）`,
    analysis.pressure.unknownImportance > 0 && `カウントがわからないポイント ${analysis.pressure.unknownImportance}点（重要ポイントの判定に含めない）`,
    analysis.pressure.unknownRally > 0 && `打球数がわからないポイント ${analysis.pressure.unknownRally}点（ラリーの長さに含めない）`,
  ].filter((text): text is string => typeof text === "string");
  return (
    <details className="rounded-2xl border bg-card px-4 py-3 text-sm" data-testid="data-notes">
      <summary className="cursor-pointer font-medium">データについて</summary>
      <ul className="mt-2 flex flex-col gap-1 text-xs text-muted-foreground">
        <li>勝敗がわかったポイント {pointsWithWinner} / {points}、結果を確認できた打球 {shotsConfirmed} / {shots}。</li>
        <li>「推定を含む」の節は、映像から推定で補った値を使っています。10本（10点）未満は割合にせず本数で示します。</li>
        {left.length > 0 && (
          <li>
            {player!.name}の集計から外したもの: {left.join("、")}。
          </li>
        )}
      </ul>
    </details>
  );
}
