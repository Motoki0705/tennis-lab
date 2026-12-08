構成監査で見つかった入口とパス検証の登録のずれを修正し、`47ea97534` にコミットしました。修正版で監査2件と入口の回帰テスト1件が通り、pre-commitも合格しました。変更前の版では影響範囲の回帰テスト122件が合格しています。

実データの2クリップは、`60000/1001` fpsを指定すると、既存の出力とフレーム数・解像度・全視点の切り出し境界が一致しました。修正版のジョブを共有queueに登録済みで、実行にはworkerの復旧が必要です。

修正版のpush前検証を独立ジョブに登録しました。PR公開はその合格後です。[作業記録](https://github.com/Motoki0705/tennis-lab/issues/3786)

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261208T082800Z_5c83857f520d_i3786-prepush-boundary"]},"pr":null,"head":"47ea97534d2ac099f174eb6cc90a7a1951aa604e","verification":[{"status":"passed","summary":"修正版で構成監査2件と入口の回帰テスト1件、pre-commitに合格"},{"status":"passed","summary":"変更前の1636da4f7で影響範囲の回帰テスト122件に合格"},{"status":"passed","summary":"実データ2クリップの切り出し計画が既存のフレーム数・解像度・全視点の境界に一致"},{"status":"not_run","summary":"実データの再構成・Codex注釈・形式比較はジョブ0-8203281518925679092_2026-12-08T08-28-01-074320907Z_1591469_i3786-match001.jobで共有queueのworker復旧待ち"}]}