## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261130T102814Z_dc9c3b266c32_registry-major-review",
      "name": "registry-major-review",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 3561.856,
      "log": "[local path]",
      "log_excerpt": "                        error_number=error.get(\"errno\"),\n                    failure = RegistryConflict(detail)\n                    failure = RegistryStateError(reason, path, detail)\n            except (AttributeError, KeyError, TypeError, ValueError) as exc:\n                raise RegistryStateError(\n>           raise failure\nE           parent.registry_native.RegistryStateError: the worktree expiry transaction must be recovered before writing the parent registry\n.agents/ops/parent/registry_native.py:118: RegistryStateError\n35.55s call     tests/e2e/agents_ops/test_parent_improvements.py::test_approved_manual_delegation_runs_once_and_failed_execution_is_not_accepted\n26.36s call     tests/e2e/agents_ops/test_review_retry.py::test_retry_recovers_latest_failure_after_same_round_capacity_deferral\nFAILED tests/e2e/agents_ops/test_board_fence.py::test_owner_changes_wait_for_send_and_then_proceed[journal]\n=========== 1 failed, 13412 passed, 4 skipped in 2782.72s (0:46:22) ============"
    }
  ]
}
