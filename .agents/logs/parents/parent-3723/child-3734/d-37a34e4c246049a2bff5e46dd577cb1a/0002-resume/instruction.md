## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261207T105935Z_3bba9f79b403_board-3734-verify",
      "name": "board-3734-verify",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 1058.565,
      "log": "[local path]",
      "log_excerpt": "=================================== FAILURES ===================================\n            pytest.fail(\"Web UI attempted a board transaction\")\nE               AssertionError: assert 503 == 200\ntests/e2e/agents_ops/test_board_web.py:1914: AssertionError\n18.93s call     tests/e2e/agents_ops/test_board.py::test_parent_lifecycle_names_and_board_failure_recovery\n9.92s setup    tests/e2e/agents_ops/test_manual_worker_runs.py::test_admission_failure_cancels_only_reserved_run_without_github[transport]\nFAILED tests/e2e/agents_ops/test_board_web.py::test_gets_and_disallowed_methods_leave_bytes_and_unread_unchanged\n================== 1 failed, 1088 passed in 371.83s (0:06:11) ==================\n{\"browser_seconds\":30,\"parents\":5,\"error\":false,\"responses\":[200,200,200],\"aborted\":[],\"errors\":[],\"screenshot\":\"[local path]"}\n{\"browser_seconds\":60,\"parents\":5,\"error\":false,\"responses\":[200,200,200,200,200,200],\"aborted\":[],\"errors\":[],\"screenshot\":\"[local path]"}"
    }
  ]
}
