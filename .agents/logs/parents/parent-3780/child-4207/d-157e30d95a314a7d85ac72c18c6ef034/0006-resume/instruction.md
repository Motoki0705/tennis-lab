## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261210T163039Z_e6eb9f93bdcb_i4207-main-prepush",
      "name": "i4207-main-prepush",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 249.476,
      "log": "[local path]",
      "log_excerpt": "..............................                                           [ 57%]\ntests/unit/utils/configuration/test_audit.py ......                      [ 59%]\ntests/unit/utils/configuration/test_contracts.py ....................... [ 68%]\n.....................                                                    [ 76%]\ntests/e2e/tennis_scene/test_preflight_cli.py .                           [ 76%]\ntests/e2e/development/test_license_documents.py ........................ [ 85%]\n.......                                                                  [ 87%]\ntests/e2e/development/test_readme_layout.py ............................ [ 98%]\n.....                                                                    [100%]\n\n======================= 272 passed in 244.57s (0:04:04) ========================\nPre-push pytest exited 0 in 249.30s"
    },
    {
      "job_id": "20261210T163039Z_521701230708_i4207-main-regression",
      "name": "i4207-main-regression",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 61.826,
      "log": "[local path]",
      "log_excerpt": "11.13s call     tests/e2e/tennis_scene/test_match_gpu_queue.py::test_failure_and_stage_timeout_are_reported_and_capacity_returns\n8.22s call     tests/integration/tennis_scene/test_match_pipeline.py::test_cpu_stage_fails_when_it_attempts_a_cuda_allocation"
    }
  ]
}
