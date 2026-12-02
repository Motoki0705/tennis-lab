## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261201T212629Z_555a9c0d812d_board-3200-regression-6",
      "name": "board-3200-regression-6",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 186.037,
      "log": "[local path]",
      "log_excerpt": "=================================== FAILURES ===================================\n    raise failure\nE   parent.registry_native.RegistryStateError: invalid ownership index entry\n19.78s call     tests/e2e/agents_ops/test_board.py::test_parent_lifecycle_names_and_board_failure_recovery\nFAILED tests/e2e/agents_ops/test_board_web.py::test_execution_session_summaries_follow_cached_herdr_identity\n============= 1 failed, 648 passed, 1 skipped in 183.40s (0:03:03) ============="
    }
  ]
}
