## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261207T123412Z_3babbd9848d4_issue3721-repair-resume-e2e",
      "name": "issue3721-repair-resume-e2e",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 101.736,
      "log": "[local path]",
      "log_excerpt": "==================================== ERRORS ====================================\n________ ERROR collecting tests/unit/agents_ops/test_worker_receipt.py _________\n5.86s call     tests/e2e/agents_ops/test_worker_receipt.py::test_receive_latest_terminal_run_without_holding_mutation_locks[resume-7-runtime_error]\n4.41s call     tests/e2e/agents_ops/test_repair_workers.py::test_uncertain_popen_keeps_the_claim_and_never_resends[failure0]\n4.07s call     tests/e2e/agents_ops/test_repair_workers.py::test_uncertain_popen_keeps_the_claim_and_never_resends[failure1]\n0.13s setup    tests/e2e/agents_ops/test_worker_receipt.py::test_receive_latest_terminal_run_without_holding_mutation_locks[resume-7-runtime_error]\n0.12s setup    tests/e2e/agents_ops/test_repair_workers.py::test_uncertain_popen_keeps_the_claim_and_never_resends[failure1]\n0.12s setup    tests/e2e/agents_ops/test_repair_workers.py::test_uncertain_popen_keeps_the_claim_and_never_resends[failure0]\n0.01s teardown tests/e2e/agents_ops/test_repair_workers.py::test_uncertain_popen_keeps_the_claim_and_never_resends[failure1]\nERROR tests/unit/agents_ops/test_worker_receipt.py - import file mismatch:\n==================== 55 passed, 1 error in 98.87s (0:01:38) ===================="
    },
    {
      "job_id": "20261207T123412Z_1d8798bed143_issue3721-repair-resume-prepush",
      "name": "issue3721-repair-resume-prepush",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 94.502,
      "log": "[local path]",
      "log_excerpt": "\ntests/e2e/agents_ops/test_agents_docs.py ............................... [ 15%]\n........................................................................ [ 53%]\n.......................                                                  [ 64%]\ntests/e2e/development/test_architecture_boundaries.py ....               [ 67%]\ntests/e2e/development/test_license_documents.py ........................ [ 79%]\n.......                                                                  [ 82%]\ntests/e2e/development/test_readme_layout.py ............................ [ 97%]\n.....                                                                    [100%]\n\n======================== 194 passed in 91.34s (0:01:31) ========================\nPre-push pytest exited 0 in 94.34s"
    }
  ]
}
