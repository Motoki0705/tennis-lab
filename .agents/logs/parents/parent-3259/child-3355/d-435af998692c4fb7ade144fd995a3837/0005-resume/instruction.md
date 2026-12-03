## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261203T045842Z_49a1282c2f24_issue-3355-review-regressions",
      "name": "issue-3355-review-regressions",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 145.191,
      "log": "[local path]",
      "log_excerpt": "0.86s call     tests/e2e/agents_ops/test_manual_worker_runs.py::test_admission_failure_cancels_only_reserved_run_without_github[transport]\n0.84s call     tests/e2e/agents_ops/test_manual_worker_runs.py::test_admission_failure_cancels_only_reserved_run_without_github[os]\n0.81s call     tests/e2e/agents_ops/test_manual_worker_runs.py::test_admission_failure_cancels_only_reserved_run_without_github[value]\n0.81s call     tests/e2e/agents_ops/test_manual_worker_runs.py::test_admission_failure_cancels_only_reserved_run_without_github[http403]\n0.14s setup    tests/e2e/agents_ops/test_manual_worker_runs.py::test_admission_failure_cancels_only_reserved_run_without_github[value]\n0.12s setup    tests/e2e/agents_ops/test_manual_worker_runs.py::test_admission_failure_cancels_only_reserved_run_without_github[os]\n0.12s setup    tests/e2e/agents_ops/test_manual_worker_runs.py::test_admission_failure_cancels_only_reserved_run_without_github[http403]\n0.11s setup    tests/e2e/agents_ops/test_manual_worker_runs.py::test_admission_failure_cancels_only_reserved_run_without_github[transport]\n0.11s setup    tests/e2e/agents_ops/test_manual_worker_runs.py::test_admission_failure_cancels_only_reserved_run_without_github[command]\n0.11s setup    tests/e2e/agents_ops/test_wait_worker.py::test_wait_uses_latest_run_and_releases_locks_even_with_matching_command_line[resume-7-runtime_error]\n0.01s teardown tests/e2e/agents_ops/test_manual_worker_runs.py::test_admission_failure_cancels_only_reserved_run_without_github[value]\n0.01s teardown tests/e2e/agents_ops/test_manual_worker_runs.py::test_admission_failure_cancels_only_reserved_run_without_github[http403]"
    },
    {
      "job_id": "20261203T045842Z_b8b0140ace4e_issue-3355-review-prepush",
      "name": "issue-3355-review-prepush",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 69.234,
      "log": "[local path]",
      "log_excerpt": "rootdir: [local path] pyproject.toml\nplugins: cov-7.1.0, hydra-core-1.3.6, anyio-4.13.0, xdist-3.8.0\ncollected 127 items\n\ntests/e2e/agents_ops/test_agents_docs.py ............................... [ 24%]\n........................................................................ [ 81%]\n....................                                                     [ 96%]\ntests/e2e/development/test_architecture_boundaries.py ....               [100%]\n\n======================== 127 passed in 65.54s (0:01:05) ========================\nPre-push pytest exited 0 in 69.01s"
    }
  ]
}
