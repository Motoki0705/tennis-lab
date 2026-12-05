## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261205T012111Z_b74d78fb3155_e006-review-base",
      "name": "e006-review-base",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 639.402,
      "log": "[local path]",
      "log_excerpt": " --terminal-mode match_complete --split train --candidate e006-1.0 --players [local path] --terminal-reference data/tennis_multiview/processed/meiji_4cam/point_outcome_gt/terminal_cause_gt.v2.json --terminal-reference-sha256 897388b61f9dfcf609222979d429e2a6bf63e7973543ce8631ccbeab5723c654"
    },
    {
      "job_id": "20261205T012111Z_4aee72a2457b_e006-review-wide",
      "name": "e006-review-wide",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 639.49,
      "log": "[local path]",
      "log_excerpt": " --terminal-mode match_complete --split train --candidate e006-1.5 --players [local path] --terminal-reference data/tennis_multiview/processed/meiji_4cam/point_outcome_gt/terminal_cause_gt.v2.json --terminal-reference-sha256 897388b61f9dfcf609222979d429e2a6bf63e7973543ce8631ccbeab5723c654"
    }
  ]
}
