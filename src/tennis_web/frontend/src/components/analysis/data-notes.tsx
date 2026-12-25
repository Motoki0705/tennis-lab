import type { PlayerForm } from "@/lib/analysis/form";
import type { AnalysisPage } from "@/lib/analysis/page-model";
import type { PlayerCard } from "@/lib/analysis/players";

/** Points whose ending is unknown: 重要ポイント leaves them out, and どう失点したか the ones the pair lost. */
function endingNote({ all, lost }: AnalysisPage["byPlayer"][string]["losses"]["unattributed"]): string | false {
  if (all === 0) return false;
  return lost ? `終わり方がわからないポイント ${all}点・うち失点${lost}点（重要ポイント・どう失点したかに含めない）` : `終わり方がわからないポイント ${all}点（重要ポイントに含めない）`;
}

/** What フォームの比較 leaves out: shots whose contact or posture could not be measured. */
function formNotes(form: PlayerForm | null): (string | false)[] {
  if (form === null) return [];
  return [
    form.withoutContact > 0 && `打点を測れなかった打球 ${form.total}本中${form.withoutContact}本（フォームの打点に含めない）`,
    form.withoutPosture > 0 && `体の傾きか膝の曲がりを測れなかった打球 ${form.total}本中${form.withoutPosture}本（フォームのその項目に含めない）`,
  ];
}

/** The one disclosure about the data: how much of the match was confirmed, and what the selected player's sections leave out. */
export function DataNotes({ page, player }: { page: AnalysisPage; player: PlayerCard | null }) {
  const { points, pointsWithWinner, shots, shotsConfirmed } = page.coverage;
  const analysis = player === null ? null : page.byPlayer[player.id];
  const left = analysis === null ? [] : [
    endingNote(analysis.losses.unattributed),
    analysis.formation !== null && analysis.formation.unknownArrangement > 0 && `4人の位置がそろわない打球 ${analysis.formation.unknownArrangement}本（配置と打球に含めない）`,
    analysis.pressure.unknownImportance > 0 && `カウントがわからないポイント ${analysis.pressure.unknownImportance}点（重要ポイントの判定に含めない）`,
    analysis.pressure.unknownRally > 0 && `打球数がわからないポイント ${analysis.pressure.unknownRally}点（ラリーの長さに含めない）`,
    ...formNotes(analysis.form),
  ].filter((text): text is string => typeof text === "string");
  return (
    <details className="rounded-2xl bg-card px-4 py-3 text-sm" data-testid="data-notes">
      <summary className="cursor-pointer font-medium">データについて</summary>
      <ul className="mt-2 flex flex-col gap-1 text-xs text-muted-foreground">
        <li>勝敗がわかったポイント {pointsWithWinner} / {points}、結果を確認できた打球 {shotsConfirmed} / {shots}。</li>
        <li>「推定を含む」の節は、映像から推定した値（打った人など）を含みます。10本（10点）未満は割合にせず本数で示します。</li>
        {page.strictOnly && <li>この試合は推定で補った集計がないため、わからない値を補わずに集計しています。</li>}
        <li>
          3Dの人の形は、SMPL-X Body と SMPL Body（Max Planck Institute for Intelligent Systems、<a href="https://creativecommons.org/licenses/by/4.0/" rel="license noreferrer" className="underline">CC BY 4.0</a>）を加工したものです。背の高さと手足の長さは映像からの推定で、顔は再現していません。<a href="/body/ATTRIBUTION.txt" className="underline">出典と変更点</a>
        </li>
        {left.length > 0 && (
          <li>
            {player!.name}の集計から外したもの: {left.join("、")}。
          </li>
        )}
      </ul>
    </details>
  );
}
