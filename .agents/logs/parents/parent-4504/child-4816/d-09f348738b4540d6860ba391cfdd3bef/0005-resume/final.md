[PR #4823](https://github.com/Motoki0705/tennis-lab/pull/4823) に親の判断を反映し、実装・検証を完了しました。

- strict・最善推定とも3,412/3,412セル一致。対象20セルの不一致も解消。
- 保留数と人の確認結果は不変。画面の変更なし。
- 全体CIの失敗22件・収集エラー8件はmainと完全一致。親の判断に従い、範囲外の修正と再実行は行っていません。

PRはready、競合なしです。正式レビューとマージは親に引き継ぎます。

PARENT_RESULT {"schema_version":2,"state":"done","wait":null,"pr":4823,"head":"fb99bc204c044dc096543f9ec2b384e9273289c2","verification":[{"status":"passed","summary":"両モード各3412セル一致。対象20セル、保留2744件・552件、人の確認結果を検証。専用DB回収済み"},{"status":"passed","summary":"単体18件、PostgreSQL結合1件、規約テスト4件、ruff・mypy合格。画面変更なし、競合なし"},{"status":"passed","summary":"PRのCI run 50563161628とmain cf3e9f503のrun 50562412980を照合し、失敗22件・収集エラー8件の集合が完全一致。親の受理判断をPR本文に記録"},{"status":"not_run","summary":"親の指示に従い、現HEADでの全体CI再実行は省略"}]}