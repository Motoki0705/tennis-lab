#4506 の実装を `d6a393466` にコミットしました。`--best-estimate`、出力・DB世代の分離、推定根拠の記録、保留比較コマンドを追加しました。

関連単体テスト163件、専用PostgreSQLでの世代分離テスト、最終修正後の追加・拡張テスト7件、pre-commit が通過しました。

**現在は独立job 5件の結果待ちです。** 再開後に69クリップのstrict全セル差分、7理由の残数、DBの後片付け、規約テストを確認し、push・PR作成へ進みます。[担当Issueに進捗を記録しました](https://github.com/Motoki0705/tennis-lab/issues/4506#issuecomment-7653760195)。

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261212T145956Z_4e530856c41f_p4506-prepush","20261212T145956Z_dfbef840ade7_p4506-analytics","20261212T145956Z_6016769a8bf1_p4506-main","20261212T145957Z_44b9e0826b48_p4506-strict","20261212T145957Z_6c82530c1db7_p4506-best"]},"pr":null,"head":"d6a393466929283ab156f08c4813f02264ca21ae","verification":[{"status":"passed","summary":"実装中の関連単体テスト163件、専用PostgreSQLでの世代分離・証拠再取得テスト1件に合格"},{"status":"passed","summary":"最終修正後の追加・拡張テスト7件とコミット時のRuff・mypyに合格"},{"status":"passed","summary":"match_001の採用シーン69クリップ46,228フレームを照合し、全視点no_active_ballは0件。非アクティブ区間の境界は単体テストで確認"}]}