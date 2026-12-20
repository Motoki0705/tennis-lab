import type { AnalysisPage } from "@/lib/analysis/page-model";

/** The one disclosure about the data: how much of the match was confirmed. */
export function DataNotes({ page }: { page: AnalysisPage }) {
  const { points, pointsWithWinner, shots, shotsConfirmed } = page.coverage;
  return (
    <details className="rounded-2xl border bg-card px-4 py-3 text-sm" data-testid="data-notes">
      <summary className="cursor-pointer font-medium">データについて</summary>
      <ul className="mt-2 flex flex-col gap-1 text-xs text-muted-foreground">
        <li>勝敗がわかったポイント {pointsWithWinner} / {points}、結果を確認できた打球 {shotsConfirmed} / {shots}。</li>
        <li>「推定を含む」の節は、映像から推定で補った値を使っています。10本（10点）未満は割合にせず本数で示します。</li>
      </ul>
    </details>
  );
}
