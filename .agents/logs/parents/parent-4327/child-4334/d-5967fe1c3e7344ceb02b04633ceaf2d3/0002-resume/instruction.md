## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261211T090642Z_e59ca66bc8fd_i4334-prepush",
      "name": "i4334-prepush",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 294.5,
      "log": "[local path]",
      "log_excerpt": "=================================== FAILURES ===================================\nE       AssertionError: library main guards:\ntests/e2e/development/test_architecture_boundaries.py:1437: AssertionError\nE       AssertionError: assert False\ntests/unit/utils/configuration/test_audit.py:22: AssertionError\nE       AssertionError: assert {'src.submodu...nt:main', ...} == {'src.submodu...nt:main', ...}\ntests/unit/utils/configuration/test_contracts.py:125: AssertionError\nFAILED tests/e2e/development/test_architecture_boundaries.py::test_library_main_guards_are_absent\nFAILED tests/unit/utils/configuration/test_audit.py::test_repository_source_satisfies_current_audit\nFAILED tests/unit/utils/configuration/test_contracts.py::test_all_inventoried_runtime_boundaries_expose_truthful_authorities\n================== 3 failed, 273 passed in 289.48s (0:04:49) ==================="
    }
  ]
}
