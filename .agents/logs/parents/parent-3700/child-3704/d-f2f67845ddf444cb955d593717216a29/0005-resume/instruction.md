## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261207T091655Z_42b4232a294f_3704-review-prepush",
      "name": "3704-review-prepush",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 322.846,
      "log": "[local path]",
      "log_excerpt": "..................                                                       [ 76%]\ntests/e2e/skills/test_knowledge_repro_paths.py .                         [ 77%]\ntests/e2e/development/test_precommit.py ...                              [ 77%]\ntests/e2e/agents_ops/test_runtime_generation.py .                        [ 77%]\ntests/e2e/development/test_license_documents.py ........................ [ 83%]\n.......                                                                  [ 85%]\ntests/e2e/development/test_readme_layout.py ............................ [ 92%]\n.....                                                                    [ 93%]\ntests/e2e/development/test_ci_test_lanes.py ............................ [100%]\n\n======================= 418 passed in 317.68s (0:05:17) ========================\nPre-push pytest exited 0 in 322.66s"
    },
    {
      "job_id": "20261207T091656Z_20c1673e5dba_3704-review-regressions",
      "name": "3704-review-regressions",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 322.209,
      "log": "[local path]",
      "log_excerpt": "17.26s call     tests/e2e/agents_ops/test_merge_gate_service.py::test_start_failure_is_visible_and_continue_launches_a_fresh_unit"
    }
  ]
}
