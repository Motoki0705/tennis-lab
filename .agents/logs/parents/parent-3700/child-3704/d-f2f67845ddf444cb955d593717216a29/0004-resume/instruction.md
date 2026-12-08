## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261207T085509Z_10ba5316977a_3704-major-prepush",
      "name": "3704-major-prepush",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 283.283,
      "log": "[local path]",
      "log_excerpt": "..................                                                       [ 76%]\ntests/e2e/skills/test_knowledge_repro_paths.py .                         [ 77%]\ntests/e2e/development/test_precommit.py ...                              [ 77%]\ntests/e2e/agents_ops/test_runtime_generation.py .                        [ 77%]\ntests/e2e/development/test_license_documents.py ........................ [ 83%]\n.......                                                                  [ 85%]\ntests/e2e/development/test_readme_layout.py ............................ [ 92%]\n.....                                                                    [ 93%]\ntests/e2e/development/test_ci_test_lanes.py ............................ [100%]\n\n======================= 418 passed in 277.98s (0:04:37) ========================\nPre-push pytest exited 0 in 283.11s"
    },
    {
      "job_id": "20261207T085509Z_8c1aa514cd5e_3704-major-regressions",
      "name": "3704-major-regressions",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 603.924,
      "log": "[local path]",
      "log_excerpt": "E   ValueError: #1: body changed during the operation; reconcile before retry\nE   KeyError: '1'\nE    +  where 1 = CompletedProcess(args=['./.venv/bin/...^^^^^^^^^^^[local path]  File \"<string>\", line 42, in unexpected_write\\nAssertionError: environment refusal performed a write\\n').returncode\nE    +  where 1 = CompletedProcess(args=['./.venv/bin/...^^^^^^^^^^^[local path]  File \"<string>\", line 42, in unexpected_write\\nAssertionError: environment refusal performed a write\\n').returncode\nE    +  where 1 = CompletedProcess(args=['./.venv/bin/...^^^^^^^^^^^[local path]  File \"<string>\", line 42, in unexpected_write\\nAssertionError: environment refusal performed a write\\n').returncode\nFAILED tests/e2e/agents_ops/test_parent_development.py::test_oversized_worker_instruction_is_refused_before_its_turn_is_saved\nFAILED tests/e2e/agents_ops/test_parent_development.py::test_changed_prose_keeps_claim_but_revoked_adoption_blocks_runtime[requirements]\nFAILED tests/e2e/agents_ops/test_parent_development.py::test_changed_prose_keeps_claim_but_revoked_adoption_blocks_runtime[adoption]\nFAILED tests/e2e/agents_ops/test_manual_worker_runs.py::test_runner_environment_refuses_before_reserving_or_capturing[launcher]\nFAILED tests/e2e/agents_ops/test_manual_worker_runs.py::test_runner_environment_refuses_before_reserving_or_capturing[runner]\nFAILED tests/e2e/agents_ops/test_manual_worker_runs.py::test_runner_environment_refuses_before_reserving_or_capturing[late-launcher]\n================== 6 failed, 272 passed in 316.25s (0:05:16) ==================="
    }
  ]
}
