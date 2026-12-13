[PR #4643](https://github.com/Motoki0705/tennis-lab/pull/4643) の実装・検証が完了しました。**収集エラーとPostgreSQLを含め、PR固有の失敗は0件です。** 正式レビューへ進めます。

| 検証項目 | 結果 |
|---|---|
| 承認済みpose | 501 clip・224,362 frame一致、payload digest一致 |
| Web events | 1,034 clip・705,950 frame一致 |
| 両レビュー | 3出自・実データ6 clipでHTTP検証合格 |
| ローカル検証 | pytest 230件、Node 19件、規約テスト374件、pre-commit合格 |

[PRのCI](https://github.com/Motoki0705/tennis-lab/actions/runs/49081122058) は失敗ID 208件、[mainのCI](https://github.com/Motoki0705/tennis-lab/actions/runs/49081124343) は216件でした。main固有のperson_trackingのsetup失敗8件はすべて解消しています。共通の収集エラー8ファイルとPostgreSQLの失敗1件が残り、両CIの結論はfailureです。

比較ジョブの成果物取得タイムアウトは、同じrunのジョブログから補いました。[子Issueの報告](https://github.com/Motoki0705/tennis-lab/issues/4571#issuecomment-7668461883) とPR本文に記録済みです。追加の判断依頼はありません。

PARENT_RESULT {"schema_version":2,"state":"done","wait":null,"pr":4643,"head":"9c74bd5dfcde4089bc7efc28a0ec7d8cf1bca7d3","verification":[{"status":"passed","summary":"承認済みpose 501 clip・224362 frameとWeb events 1034 clip・705950 frameを全件照合。payload digest一致"},{"status":"passed","summary":"3出自の実データ6 clipで両レビューのHTTP読込とraw・採用結果の表示を確認"},{"status":"passed","summary":"関連pytest 230件、Node 19件、規約テスト374件、pre-commit合格。関連pytestはPRのCIでも全件合格"},{"status":"passed","summary":"PR run 49081122058とmain run 49081124343を比較。収集エラー・PostgreSQLを含むPR固有の失敗0件。既存の共通失敗により両CIの結論はfailure"}]}