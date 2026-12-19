#4779 を `565ef6e4e` にコミットしました。対象テスト 118 件と Ruff・mypy・pre-commit が通りました。既存集計との衝突を避けるため、統計の生成版を v21 に更新しました。

実試合の比較、analytics 全体のテスト、規約テストは独立ジョブで検証中です。規約テストは前景での実行が長引いたため、中断して再投入しました。専用 DB の削除確認、push、PR 作成は結果受領後に進めます。

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261219T143121Z_28ea2fa6859b_tl4779-match-565ef6e4e","20261219T143121Z_718947460bcb_tl4779-tests-565ef6e4e","20261219T143122Z_b89dd518b7f0_tl4779-prepush-565ef6e4e"]},"pr":null,"head":"565ef6e4ed0339b94f4c9ddba5bb62464639f8f3","verification":[{"status":"passed","summary":"対象の単体・結合テスト118件が21.30秒で合格。追加43件。"},{"status":"passed","summary":"変更したPython 11ファイルのRuff・mypyとコミット時のpre-commitに合格。"}]}