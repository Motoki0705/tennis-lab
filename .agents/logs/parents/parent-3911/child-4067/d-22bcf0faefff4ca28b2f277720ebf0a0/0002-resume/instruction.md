## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261209T141903Z_581454918e61_i4067-vllm-cpu-render-parity-v2",
      "name": "i4067-vllm-cpu-render-parity-v2",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 132.339,
      "log": "[local path]",
      "log_excerpt": "Error in sitecustomize; set PYTHONVERBOSE for traceback:\nModuleNotFoundError: No module named 'smplx'"
    },
    {
      "job_id": "20261209T141927Z_b93a71a084ec_i4067-prepush-publish-v4",
      "name": "i4067-prepush-publish-v4",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 273.505,
      "log": "[local path]",
      "log_excerpt": "=================================== FAILURES ===================================\nE       AssertionError: assert False\ntests/unit/utils/configuration/test_audit.py:22: AssertionError\nE       AssertionError: assert {'src.submodu...nt:main', ...} == {'src.submodu...nt:main', ...}\ntests/unit/utils/configuration/test_contracts.py:125: AssertionError\nFAILED tests/unit/utils/configuration/test_audit.py::test_repository_source_satisfies_current_audit\nFAILED tests/unit/utils/configuration/test_contracts.py::test_all_inventoried_runtime_boundaries_expose_truthful_authorities\n================== 2 failed, 276 passed in 268.45s (0:04:28) ==================="
    }
  ]
}
