## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261207T092605Z_9108a0858f69_3704-integrated-prepush",
      "name": "3704-integrated-prepush",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 321.251,
      "log": "[local path]",
      "log_excerpt": "..................                                                       [ 76%]\ntests/e2e/skills/test_knowledge_repro_paths.py .                         [ 77%]\ntests/e2e/development/test_precommit.py ...                              [ 77%]\ntests/e2e/agents_ops/test_runtime_generation.py .                        [ 77%]\ntests/e2e/development/test_license_documents.py ........................ [ 83%]\n.......                                                                  [ 85%]\ntests/e2e/development/test_readme_layout.py ............................ [ 92%]\n.....                                                                    [ 93%]\ntests/e2e/development/test_ci_test_lanes.py ............................ [100%]\n\n======================= 418 passed in 316.36s (0:05:16) ========================\nPre-push pytest exited 0 in 321.08s"
    },
    {
      "job_id": "20261207T092605Z_cdc76d9d77d7_3704-integrated-regressions",
      "name": "3704-integrated-regressions",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 350.306,
      "log": "[local path]",
      "log_excerpt": "21.86s call     tests/e2e/agents_ops/test_progression_cli.py::test_saved_terminal_review_recovers_after_controller_error"
    }
  ]
}
