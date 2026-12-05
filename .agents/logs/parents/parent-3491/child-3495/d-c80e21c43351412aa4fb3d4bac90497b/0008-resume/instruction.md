## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261205T015625Z_61b657f966c8_e011-combined-train",
      "name": "e011-combined-train",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 505.778,
      "log": "[local path]",
      "log_excerpt": "Evaluation HEAD 5205bb95b17b3a6e05179e195c45437dad2d33e2\nined --terminal-mode match_complete --split train --candidate e011 --players [local path] --terminal-reference data/tennis_multiview/processed/meiji_4cam/point_outcome_gt/terminal_cause_gt.v2.json --terminal-reference-sha256 897388b61f9dfcf609222979d429e2a6bf63e7973543ce8631ccbeab5723c654\nTrain-only output verified\n5ce3d930b6af15cdab0a87bebb384ddc4d431273e1e197094bfb5554f348a5d6  [local path]  [local path]"
    },
    {
      "job_id": "20261205T020015Z_dd307e8a7491_e011-wrong-fact-audit",
      "name": "e011-wrong-fact-audit",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 61.597,
      "log": "[local path]",
      "log_excerpt": "9f82f7696d75e7e46127bb60f17b160836c99e8012f9d57e9a3f1caa4081431c  [local path]"
    }
  ]
}
