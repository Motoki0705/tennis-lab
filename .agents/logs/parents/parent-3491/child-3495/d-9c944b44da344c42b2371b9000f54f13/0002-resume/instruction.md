## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261205T015536Z_74fb0a71f2b9_e010-main",
      "name": "e010-main",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 32.648,
      "log": "[local path]",
      "log_excerpt": "Train evaluation failed before publishing a report."
    },
    {
      "job_id": "20261205T015536Z_2a2271a96acf_e010-c20-unconstrained",
      "name": "e010-c20-unconstrained",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 31.437,
      "log": "[local path]",
      "log_excerpt": "c18a7e90877e8b504baf2 --split train --terminal-mode unconstrained --players [local path] --terminal-reference data/tennis_multiview/processed/meiji_4cam/point_outcome_gt/terminal_cause_gt.v2.json --terminal-reference-sha256 897388b61f9dfcf609222979d429e2a6bf63e7973543ce8631ccbeab5723c654 \nC20 unconstrained train evaluation stopped before completing the inventory."
    },
    {
      "job_id": "20261205T015536Z_0a01a14b3d91_e010-c20-match-complete",
      "name": "e010-c20-match-complete",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 30.709,
      "log": "[local path]",
      "log_excerpt": "18a7e90877e8b504baf2 --split train --terminal-mode match_complete --players [local path] --terminal-reference data/tennis_multiview/processed/meiji_4cam/point_outcome_gt/terminal_cause_gt.v2.json --terminal-reference-sha256 897388b61f9dfcf609222979d429e2a6bf63e7973543ce8631ccbeab5723c654 \nC20 match_complete train evaluation stopped before completing the inventory."
    }
  ]
}
