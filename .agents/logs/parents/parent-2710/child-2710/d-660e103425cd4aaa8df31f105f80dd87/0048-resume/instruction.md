## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261205T013413Z_9bbcdc4a6688_i2710-gsir-floor-apron-score-32",
      "name": "i2710-gsir-floor-apron-score-32",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 26.741,
      "log": "[local path]",
      "log_excerpt": "dited\": 411777}}, \"missing_boundary_counts\": {\"mask_only\": 4, \"shadow_only\": 11, \"both\": 11, \"neither\": 1, \"incomplete_shadow_visibility\": 2}}, \"a3\": {\"passed\": false, \"areas\": {\"play\": {\"pixels\": 6303622, \"edited\": 5651885}, \"apron\": {\"pixels\": 1969384, \"edited\": 1873712}}, \"missing_boundary_counts\": {\"mask_only\": 0, \"shadow_only\": 12, \"both\": 4, \"neither\": 0, \"incomplete_shadow_visibility\": 0}}}"
    }
  ]
}
