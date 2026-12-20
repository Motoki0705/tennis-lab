import { FORM_FEATURE_LABEL, type FormAnalysis } from "@/lib/analysis/form";
import type { AnalysisPage } from "@/lib/analysis/page-model";
import { SHOT_POSE_FEATURES } from "@/lib/contract/shot-pose";
import type { PlayerCard } from "@/lib/analysis/players";

/** Points whose ending is unknown: 重要ポイント leaves them out, and どう失点したか the ones the pair lost. */
function endingNote({ all, lost }: AnalysisPage["byPlayer"][string]["losses"]["unattributed"]): string | false {
  if (all === 0) return false;
  return lost ? `終わり方がわからないポイント ${all}点・うち失点${lost}点（重要ポイント・どう失点したかに含めない）` : `終わり方がわからないポイント ${all}点（重要ポイントに含めない）`;
}

/** What フォームの違い leaves out of the player's strokes: shots without a known result, and shots whose posture could not be measured. */
function formNotes(form: FormAnalysis | null): (string | false)[] {
  if (form === null) return [];
  const { resultUnknown, missing } = form.excluded;
  const unmeasured = SHOT_POSE_FEATURES.filter((name) => missing[name] > 0).map((name) => `${FORM_FEATURE_LABEL[name]}${missing[name]}本`);
  return [
    resultUnknown > 0 && `結果がわからない打球 ${resultUnknown}本（フォームの違いに含めない）`,
    unmeasured.length > 0 && `姿勢を測れなかった打球 ${unmeasured.join("・")}（フォームの違いのその項目に含めない）`,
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
    <details className="rounded-2xl border bg-card px-4 py-3 text-sm" data-testid="data-notes">
      <summary className="cursor-pointer font-medium">データについて</summary>
      <ul className="mt-2 flex flex-col gap-1 text-xs text-muted-foreground">
        <li>勝敗がわかったポイント {pointsWithWinner} / {points}、結果を確認できた打球 {shotsConfirmed} / {shots}。</li>
        <li>「推定を含む」の節は、映像から推定した値（打った人など）を含みます。10本（10点）未満は割合にせず本数で示します。</li>
        {left.length > 0 && (
          <li>
            {player!.name}の集計から外したもの: {left.join("、")}。
          </li>
        )}
      </ul>
    </details>
  );
}
