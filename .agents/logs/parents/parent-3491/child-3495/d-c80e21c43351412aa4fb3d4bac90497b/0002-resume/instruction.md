## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261205T001202Z_f1093521c1bc_e002-baseline-train",
      "name": "e002-baseline-train",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 759.542,
      "log": "[local path]",
      "log_excerpt": "Evaluation HEAD 12d0555a8d5ba5331f6a9d0330149078a5346954\n --terminal-mode match_complete --split train --candidate baseline --players [local path] --terminal-reference data/tennis_multiview/processed/meiji_4cam/point_outcome_gt/terminal_cause_gt.v2.json --terminal-reference-sha256 897388b61f9dfcf609222979d429e2a6bf63e7973543ce8631ccbeab5723c654\n2cbf4468f2df676966b5944d7dd82d819a13ba208e9ad66b15902ca5a2d9f3ac  [local path]"
    },
    {
      "job_id": "20261205T001847Z_0c520d5e778e_e002-baseline-stress",
      "name": "e002-baseline-stress",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 228.994,
      "log": "[local path]",
      "log_excerpt": "Evaluation HEAD 12d0555a8d5ba5331f6a9d0330149078a5346954\ninal-mode match_complete --split train --candidate baseline-stress --players [local path] --terminal-reference data/tennis_multiview/processed/meiji_4cam/point_outcome_gt/terminal_cause_gt.v2.json --terminal-reference-sha256 897388b61f9dfcf609222979d429e2a6bf63e7973543ce8631ccbeab5723c654\ne2b94106b850c7fec979fdea2814cc9777ec9179acdb5740e97c5dd9b47953bf  [local path]"
    }
  ]
}
