[PR #4823](https://github.com/Motoki0705/tennis-lab/pull/4823) を更新し、#4804 との競合を解消しました。

| 検証 | strict | 最善推定 |
|---|---:|---:|
| セル一致数 | 3,412/3,412 | 3,412/3,412 |
| 保留数 | 2,744 | 552 |
| 世代IDを除く変更セル | 0 | 0 |

対象20セルも全件一致し、人の確認結果と `unknown` は不変です。画面・集計・保留規則は変更していません。専用DBは回収済みです。

**親の判断が必要です。** [全体CI](https://github.com/Motoki0705/tennis-lab/actions/runs/50563161628/attempts/1) は変更範囲外で22件失敗、8件の収集エラーがありました。現HEADでもEvent VLMの収集エラーを再現したため、全体CIの再実行は保留しています。範囲外の障害を別件として扱うか、解消まで受入を待つかの判断をお願いします。

PARENT_RESULT {"schema_version":2,"state":"needs_parent","wait":null,"pr":4823,"head":"fb99bc204c044dc096543f9ec2b384e9273289c2","verification":[{"status":"passed","summary":"現HEADでstrict・最善推定とも3412/3412セル一致。対象20セルのAPI再集計も全件一致"},{"status":"passed","summary":"保留2744件・552件と人の確認結果は不変。世代IDを除く帳票差分0件。専用DB回収済み"},{"status":"passed","summary":"単体18件、PostgreSQL結合1件、規約テスト4件、ruff・mypy合格。mainとの競合なし"},{"status":"failed","summary":"前の版の全体CIは変更範囲外で22件失敗、8件収集エラー。現HEADでもEvent VLMの_promptのImportErrorを再現"},{"status":"not_run","summary":"現HEADの全体CI再実行は範囲外の収集エラーが残るため保留。親の判断が必要"}]}