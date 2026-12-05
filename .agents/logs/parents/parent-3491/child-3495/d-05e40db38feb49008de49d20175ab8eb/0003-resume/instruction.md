## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261205T012757Z_a38635f5d490_e008-candidate-train",
      "name": "e008-candidate-train",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 639.661,
      "log": "[local path]",
      "log_excerpt": "outputs/e008/baseline.json: OK\nHEAD bfd1ade85204f56a0bbb5982e13bdb40d8fba6e7\n-terminal-mode match_complete --split train --candidate candidate --players [local path] --terminal-reference data/tennis_multiview/processed/meiji_4cam/point_outcome_gt/terminal_cause_gt.v2.json --terminal-reference-sha256 897388b61f9dfcf609222979d429e2a6bf63e7973543ce8631ccbeab5723c654 \nb251ddf3391c33948a9eb395cdc50e595d8b9b772b67eb24b79e2ea66f6feed4  outputs/e008/candidate.json\n39e12bb777a500d94e048f11e69e8a0af4597c7eeb0be2acce3289b51b372e11  outputs/e008/compare.json"
    }
  ]
}
