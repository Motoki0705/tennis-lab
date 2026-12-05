## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261205T004138Z_4652635119f9_e001-candidate-bounds",
      "name": "e001-candidate-bounds",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 121.011,
      "log": "[local path]",
      "log_excerpt": "outputs/e001/baseline-train.json: OK\nMeasured unconstrained/B-control\nMeasured match_complete/B-control\nTrain-only diagnostic and evaluator parity completed\nbaseline-train.json: OK\ndiagnostic-dp-train.json: OK\ncompare-train.json: OK\ndiagnostics-train.json: OK\nE001-tables.md: OK"
    }
  ]
}
