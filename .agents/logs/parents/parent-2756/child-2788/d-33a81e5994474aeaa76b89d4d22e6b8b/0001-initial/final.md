#2788 の設定を6モジュールへ分割し、52ファイルの import と監査用 validator 8件の参照を更新しました。旧 import・非正規の記号参照・YAML 差分は0件です。Ruff、mypy、`git check-ignore`、境界検査の故障注入が通過しました。

キャッシュ計測では、`src` 全体の digest と `court_detection/cam0` の実行キーが更新されました。`multiview_pose` と `multiview_tracking` のローカル digest は移設前後で一致しました。[計測結果]([local path])

一時 CPython 3.11.17 と専用 PostgreSQL 17 で、指定の回帰テストと frozen V4 の照合を開始しました。結果受領後にコミットし、#2791 の状態に合わせて ready PR を作成します。[実行ログ]([local path])

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261129T020617Z_2dea439ccc0c_issue-2788-scene-regression"]}}