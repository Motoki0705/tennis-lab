## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261207T102952Z_b9a0e7bd8dc1_parent-records-regressions",
      "name": "parent-records-regressions",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 768.25,
      "log": "[local path]",
      "log_excerpt": "FAILED tests/e2e/agents_ops/test_progression_regressions.py::test_blocker_routes_to_creating_session_and_receipts_explain_outcome[objected]\nFAILED tests/e2e/agents_ops/test_progression_regressions.py::test_blocker_routes_to_creating_session_and_receipts_explain_outcome[missing_report]\nFAILED tests/e2e/agents_ops/test_parent_completion_resume.py::test_closed_standalone_parent_resumes_same_session_and_finishes[False-waiting]\nFAILED tests/e2e/agents_ops/test_parent_completion_resume.py::test_closed_standalone_parent_resumes_same_session_and_finishes[False-failed]\nFAILED tests/e2e/agents_ops/test_parent_completion_resume.py::test_closed_standalone_parent_resumes_same_session_and_finishes[True-waiting]\nFAILED tests/e2e/agents_ops/test_parent_completion_resume.py::test_closed_standalone_parent_resumes_same_session_and_finishes[True-failed]\nFAILED tests/e2e/agents_ops/test_parent_self_work.py::test_split_preserves_self_reservation_and_allows_only_stopping_it\nFAILED tests/e2e/agents_ops/test_decision_capture.py::test_journal_fault_never_changes_worker_exit_or_launches_a_retry[outbox_lock-0]\nFAILED tests/e2e/agents_ops/test_decision_capture.py::test_journal_fault_never_changes_worker_exit_or_launches_a_retry[outbox_lock-17]\nFAILED tests/e2e/agents_ops/test_decision_capture.py::test_invalid_worker_input_stays_rejected_when_rejection_capture_fails\nFAILED tests/e2e/agents_ops/test_knowledge_merge.py::test_public_knowledge_merge_and_acceptance[companion-retired-self]\n19 failed, 273 passed in 765.34s (0:12:45)"
    },
    {
      "job_id": "20261207T102952Z_12ce866d4b67_prepush",
      "name": "prepush",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 306.837,
      "log": "[local path]",
      "log_excerpt": "..................                                                       [ 76%]\ntests/e2e/skills/test_knowledge_repro_paths.py .                         [ 77%]\ntests/e2e/development/test_precommit.py ...                              [ 77%]\ntests/e2e/agents_ops/test_runtime_generation.py .                        [ 77%]\ntests/e2e/development/test_license_documents.py ........................ [ 83%]\n.......                                                                  [ 85%]\ntests/e2e/development/test_readme_layout.py ............................ [ 92%]\n.....                                                                    [ 93%]\ntests/e2e/development/test_ci_test_lanes.py ............................ [100%]\n\n======================= 418 passed in 301.57s (0:05:01) ========================\nPre-push pytest exited 0 in 306.67s"
    }
  ]
}
