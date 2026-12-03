## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261201T151319Z_3f547024c276_i3136-web-events-pilot",
      "name": "i3136-web-events-pilot",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 3433.637,
      "log": "[local path]",
      "log_excerpt": "web_events: 7 clip reviews failed; see report.json"
    },
    {
      "job_id": "20261201T151250Z_ea7b56d877b2_i3136-prepush",
      "name": "i3136-prepush",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 235.27,
      "log": "[local path]",
      "log_excerpt": "=================================== FAILURES ===================================\nE       AssertionError: assert False\ntests/unit/utils/configuration/test_audit.py:22: AssertionError\nE       AssertionError: assert {'src.submodu...nt:main', ...} == {'src.submodu...nt:main', ...}\ntests/unit/utils/configuration/test_contracts.py:125: AssertionError\nFAILED tests/unit/utils/configuration/test_audit.py::test_repository_source_satisfies_current_audit\nFAILED tests/unit/utils/configuration/test_contracts.py::test_all_inventoried_runtime_boundaries_expose_truthful_authorities\n================== 2 failed, 208 passed in 229.89s (0:03:49) ==================="
    }
  ]
}
