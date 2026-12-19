#4780 の P1〜P4 を `3dced4bc4` に実装しました。関連テスト126件と pre-commit の Ruff・mypy は合格です。

API・画面の観測形式を維持するため、位置生成版を v2 に更新し、推定材料専用の列を追加しました。既存 DB では Alembic `0019_position_support` と位置の再生成が必要です。

実データ比較、両モードの API 照合、PostgreSQL 結合テスト、push 前テスト、追加の型検査の差分確認は独立ジョブで実行中です。結果受領後に検証と DB の削除を確認し、PR を作成します。

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261219T143141Z_0929db6d432e_tl4780-match","20261219T143142Z_93c8432932ac_tl4780-postgres-tests","20261219T143142Z_8787990ec739_tl4780-prepush","20261219T143143Z_d3ad725a115d_tl4780-type-diff"]},"pr":null,"head":"3dced4bc4040eda6690c1f7d0990b7aa5cf6669b","verification":[{"status":"passed","summary":"関連pytest 126件合格、27.48秒。位置単体テストは7件から25件へ増加"},{"status":"passed","summary":"変更ファイルのRuffと指定のmypy、コミット時のpre-commit合格"},{"status":"not_run","summary":"match_001の前後比較・両モードのverify_match・PostgreSQL結合・prepush・追加の型検査差分は独立ジョブの結果待ち"}]}