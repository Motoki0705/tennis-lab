先頭3クリップの人手スコアが **0–0 → 1–0 → 1–1 → 1–2** と連続することを確認し、共有GPUキューに通し実行を1件登録しました。既定のレビュー済みモードで `--strict` を使い、再構成・統計ともに新しい出力先を指定しました。段ごとの期限は4時間、実行見込みは約4時間半です。 [登録記録](https://github.com/Motoki0705/tennis-lab/pull/4127#issuecomment-7560767774)

終了後は停止理由と再開手順を確認し、`clip_002` の注釈比較と、明示したAIモードの集計結果を #4127 に追記します。

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"queue","job_ids":["0-8203160931297055523_2026-12-09T17-57-48-702944476Z_2634108_i4033-continuous-reviewed.job"]},"pr":4126,"head":"42a9d4ebb6d585837d5dd2634d38a3ea2cb24f56","verification":[{"status":"passed","summary":"先頭3クリップの人手スコアとサーバー順の連続性、入力目録、実行環境と新しい出力先を確認"}]}