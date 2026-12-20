[PR #4845](https://github.com/Motoki0705/tennis-lab/pull/4845) を ready で提出しました。検証版は `72343a8c7` です。

- 最善推定の保留は **552 → 474 セル**。変更した 117 セルと見直し対象 8 点の根拠表を PR に掲載しました。
- strict 全 3,412 セルの内容、人の確認値、保護対象 374 セルは不変です。
- API 照合は両モード各 3,412 件、位置 108 件が一致しました。
- ローカル回帰 1,162 件、PostgreSQL 結合 7 件、規約 210 件、フロント 192 件、ruff・mypy、Tennis Web CI が合格しました。専用 DB は削除済みです。

**親の判断が必要です。** [全体 CI](https://github.com/Motoki0705/tennis-lab/actions/runs/50595584563) は未合格ですが、残った失敗 22 件と収集エラー 8 種はすべて[基準 main](https://github.com/Motoki0705/tennis-lab/actions/runs/50582328085)にも存在します。今回固有の失敗は解消済みです。既存の CI 失敗を担当範囲外として受け入れるか判断してください。

PARENT_RESULT {"schema_version":2,"state":"needs_parent","wait":null,"pr":4845,"head":"72343a8c781022f091b5d6c93e9f435344145a1d","verification":[{"status":"passed","summary":"最善推定552→474保留、変更117セル。保護対象374セルと人の確認値を維持"},{"status":"passed","summary":"strict全3412セルの内容が一致し、両モードのverify_match各3412セル・位置108セル一致。専用DB削除済み"},{"status":"passed","summary":"回帰1162件、PostgreSQL結合7件、規約210件、フロント192件、ruff・mypy、Tennis Web CI全3ジョブ合格"},{"status":"failed","summary":"全体CIは失敗22件・収集エラー8種。12テストジョブの比較で全件が基準mainにも存在し、今回固有の失敗は0件。受入判断を親に依頼"}]}