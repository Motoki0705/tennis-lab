## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261202T071851Z_8fe8633e9028_pr3219-major-codex-rust",
      "name": "pr3219-major-codex-rust",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 973.488,
      "log": "[local path]",
      "log_excerpt": "2026-12-02T07:34:29.450009Z ERROR codex_api::endpoint::responses_websocket: failed to connect to websocket: HTTP error: 401 Unauthorized, url: wss:[local path] ERROR codex_app_server: Codex could not find bubblewrap on PATH. Install bubblewrap with your OS package manager. See the sandbox prerequisites: https://developers.openai.com/codex/concepts/sandboxing#prerequisites. Codex will use the bundled bubblewrap in the meantime.\n2026-12-02T07:34:33.350476Z ERROR codex_app_server: Codex could not find bubblewrap on PATH. Install bubblewrap with your OS package manager. See the sandbox prerequisites: https://developers.openai.com/codex/concepts/sandboxing#prerequisites. Codex will use the bundled bubblewrap in the meantime.\n2026-12-02T07:34:36.819927Z ERROR codex_app_server: Codex could not find bubblewrap on PATH. Install bubblewrap with your OS package manager. See the sandbox prerequisites: https://developers.openai.com/codex/concepts/sandboxing#prerequisites. Codex will use the bundled bubblewrap in the meantime.\n2026-12-02T07:34:40.928211Z ERROR codex_app_server: Codex could not find bubblewrap on PATH. Install bubblewrap with your OS package manager. See the sandbox prerequisites: https://developers.openai.com/codex/concepts/sandboxing#prerequisites. Codex will use the bundled bubblewrap in the meantime.\n2026-12-02T07:34:48.089943Z ERROR codex_app_server: Codex could not find bubblewrap on PATH. Install bubblewrap with your OS package manager. See the sandbox prerequisites: https://developers.openai.com/codex/concepts/sandboxing#prerequisites. Codex will use the bundled bubblewrap in the meantime.\n2026-12-02T07:34:57.351795Z ERROR codex_app_server: Codex could not find bubblewrap on PATH. Install bubblewrap with your OS package manager. See the sandbox prerequisites: https://developers.openai.com/codex/concepts/sandboxing#prerequisites. Codex will use the bundled bubblewrap in the meantime.\n2026-12-02T07:34:59.336026Z ERROR codex_api::endpoint::responses_websocket: failed to connect to websocket: HTTP error: 401 Unauthorized, url: wss:[local path] ERROR codex_app_server: Codex could not find bubblewrap on PATH. Install bubblewrap with your OS package manager. See the sandbox prerequisites: https://developers.openai.com/codex/concepts/sandboxing#prerequisites. Codex will use the bundled bubblewrap in the meantime.\ntest result: ok. 23 passed; 0 failed; 4 ignored; 0 measured; 0 filtered out; finished in 90.59s\ntest result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.50s\ntest result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s"
    },
    {
      "job_id": "20261202T072858Z_e0c9a4c2816a_pr3219-major-ci-cpu",
      "name": "pr3219-major-ci-cpu",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 12818.986,
      "log": "[local path]",
      "log_excerpt": "=================================== FAILURES ===================================\nmessage_world = World(board=namespace(activity=<module 'board.activity' from '[local path]', retired_at=None, session_key=None)}, fake=FakeNotifier(accepting=True, fail_once_for=set(), calls=[], accepted={}))\n                ).fetchone() == (\"delivery_failed\", \"notification_uncertain\", 0)\n                    pytest.fail(\"delivery did not reach the fake notifier\")\nE       AssertionError: assert 'active' == 'released'\ntests/e2e/agents_ops/test_board_fence.py:261: AssertionError\nE           AssertionError: assert {'pid': 11, 'boot_id': 'boot', 'start_ticks': '20'} in []\ntests/unit/agents_ops/test_worktree_references.py:244: AssertionError\nFAILED tests/e2e/agents_ops/test_board_fence.py::test_owner_changes_wait_for_send_and_then_proceed[expiry]\nFAILED tests/unit/agents_ops/test_worktree_references.py::test_managed_records_make_opaque_pids_related[owner]\n== 2 failed, 27948 passed, 109 skipped, 2329 warnings in 12421.42s (3:27:01) ==="
    },
    {
      "job_id": "20261202T072858Z_268d7c675499_pr3219-major-ci-support",
      "name": "pr3219-major-ci-support",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 373.842,
      "log": "[local path]",
      "log_excerpt": "test result: ok. 2 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.01s\ntest result: ok. 4 passed; 0 failed; 1 ignored; 0 measured; 0 filtered out; finished in 0.00s\ntest result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s\ntest result: ok. 3 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s\ntest result: ok. 22 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 10.55s\ntest result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s\nError parsing format: template: :1:2: executing \"\" at <.Status>: can't evaluate field Status in type *events.Message\nTraceback (most recent call last):\nRuntimeError: isolated PostgreSQL did not become healthy"
    },
    {
      "job_id": "20261202T072857Z_4f8d64ed90c6_pr3219-major-red-callback",
      "name": "pr3219-major-red-callback",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 400.335,
      "log": "[local path]",
      "log_excerpt": "E   BrokenPipeError: [Errno 32] Broken pipe\nFAILED tests/e2e/agents_ops/test_codex_terminal_clear.py::test_clear_pauses_codex_receiver_without_herdr_pane_record[no-binding]\nFAILED tests/e2e/agents_ops/test_codex_terminal_clear.py::test_clear_pauses_codex_receiver_without_herdr_pane_record[legacy-payload]\nFAILED tests/e2e/agents_ops/test_codex_terminal_clear.py::test_clear_pauses_codex_receiver_without_herdr_pane_record[display-rejected]\nFAILED tests/e2e/agents_ops/test_codex_terminal_clear.py::test_resume_dispatch_outlives_the_tui_callback[kill-callback-group]\nFAILED tests/e2e/agents_ops/test_codex_terminal_clear.py::test_resume_dispatch_outlives_the_tui_callback[blocked-sends]\n============================== 5 failed in 20.86s ==============================\nexpected pre-fix failure test_clear_pauses_codex_receiver_without_herdr_pane_record[no-binding]\nexpected pre-fix failure test_clear_pauses_codex_receiver_without_herdr_pane_record[legacy-payload]\nexpected pre-fix failure test_clear_pauses_codex_receiver_without_herdr_pane_record[display-rejected]\nexpected pre-fix failure test_resume_dispatch_outlives_the_tui_callback[blocked-sends]\nexpected pre-fix failure test_resume_dispatch_outlives_the_tui_callback[kill-callback-group]"
    }
  ]
}
