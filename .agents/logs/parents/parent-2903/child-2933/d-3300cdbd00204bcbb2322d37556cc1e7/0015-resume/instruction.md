## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261130T125112Z_5aea727cc334_registry-review-verified",
      "name": "registry-review-verified",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 5806.234,
      "log": "[local path]",
      "log_excerpt": ">                   with pytest.raises(ProcessLookupError):\nE                   Failed: DID NOT RAISE ProcessLookupError\ntests/e2e/agents_ops/test_shared_memory_publish.py:455: Failed\n        with pytest.raises(ValueError, match=\"undelivered planning decision\"):\n>       raise AssertionError(\"fixture did not reach the expected state\")\nE       AssertionError: fixture did not reach the expected state\n./tests/e2e/agents_ops/test_dispatcher_supervisor.py:1844: AssertionError\n53.17s call     tests/e2e/agents_ops/test_parent_improvements.py::test_approved_manual_delegation_runs_once_and_failed_execution_is_not_accepted\nFAILED tests/e2e/agents_ops/test_progression_cli.py::test_machine_notifications_do_not_claim_parent_verification\nFAILED tests/e2e/agents_ops/test_shared_memory_publish.py::test_sigterm_during_git_preparation_leaves_no_temporary_paths_or_registration\nFAILED tests/e2e/agents_ops/test_parent_development.py::test_preflight_decision_paths[approve]\n=========== 3 failed, 13411 passed, 4 skipped in 4544.28s (1:15:44) ============"
    }
  ]
}
