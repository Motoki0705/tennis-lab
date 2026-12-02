## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261201T170245Z_89106da23e36_corpus-prepush-serial",
      "name": "corpus-prepush-serial",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 307.386,
      "log": "[local path]",
      "log_excerpt": "=================================== FAILURES ===================================\nE       AssertionError: assert False\ntests/unit/utils/configuration/test_audit.py:22: AssertionError\nFAILED tests/unit/utils/configuration/test_audit.py::test_repository_source_satisfies_current_audit\n================== 1 failed, 424 passed in 301.43s (0:05:01) ==================="
    }
  ]
}
