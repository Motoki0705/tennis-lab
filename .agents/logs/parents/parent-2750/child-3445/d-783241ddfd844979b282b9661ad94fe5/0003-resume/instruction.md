## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261203T153800Z_1d26b9b3a098_i3445-train-bundle",
      "name": "i3445-train-bundle",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 2975.216,
      "log": "[local path]",
      "log_excerpt": "}\n{\n  \"schema_version\": 1,\n  \"path\": \"data/event_vlm/event-vlm-sft-v1-train-v1/train.tar\",\n  \"rclone_config\": \"[local path]",\n  \"type\": \"file\",\n  \"size_bytes\": 23800309760,\n  \"modified\": \"2026-12-03T15:40:23.348Z\",\n  \"id\": \"1Kaam701orNORX-r9hPMnweSeCPzOHrl1\",\n  \"mime_type\": null\n}\nc61eaac36763dcf73a0c166605843df1543ba65ceedd06a519f8601ac6dba29e  outputs/event_vlm/sft/m4-a1/train-input/files.json"
    },
    {
      "job_id": "20261203T155756Z_3d0fe71eba85_i3445-prepush",
      "name": "i3445-prepush",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 245.46,
      "log": "[local path]",
      "log_excerpt": "=================================== FAILURES ===================================\nE       AssertionError: library main guards:\ntests/e2e/development/test_architecture_boundaries.py:1403: AssertionError\nE       AssertionError: assert False\ntests/unit/utils/configuration/test_audit.py:22: AssertionError\nE       AssertionError: assert {'src.submodu...nt:main', ...} == {'src.submodu...nt:main', ...}\ntests/unit/utils/configuration/test_contracts.py:125: AssertionError\nFAILED tests/e2e/development/test_architecture_boundaries.py::test_library_main_guards_are_absent\nFAILED tests/unit/utils/configuration/test_audit.py::test_repository_source_satisfies_current_audit\nFAILED tests/unit/utils/configuration/test_contracts.py::test_all_inventoried_runtime_boundaries_expose_truthful_authorities\n================== 3 failed, 283 passed in 240.87s (0:04:00) ==================="
    }
  ]
}
