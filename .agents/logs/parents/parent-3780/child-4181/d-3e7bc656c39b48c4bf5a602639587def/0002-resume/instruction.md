## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261210T030502Z_f27dea941b40_i4181-prepush-937a6f9f7",
      "name": "i4181-prepush-937a6f9f7",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 258.471,
      "log": "[local path]",
      "log_excerpt": "=================================== FAILURES ===================================\nE       AssertionError: removed tennis-scene imports:\ntests/e2e/development/test_architecture_boundaries.py:2075: AssertionError\nE       AssertionError: import tennis-scene configuration symbols from their owning modules:\ntests/e2e/development/test_architecture_boundaries.py:2649: AssertionError\nFAILED tests/e2e/development/test_architecture_boundaries.py::test_tennis_scene_removed_modules_have_no_imports\nFAILED tests/e2e/development/test_architecture_boundaries.py::test_tennis_scene_configuration_consumers_import_from_domain_modules\n================== 2 failed, 270 passed in 253.59s (0:04:13) ==================="
    }
  ]
}
