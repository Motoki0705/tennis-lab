## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261207T122816Z_454bb835a03f_board-message-regression",
      "name": "board-message-regression",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 101.229,
      "log": "[local path]",
      "log_excerpt": "........................................................................ [ 24%]\n........................................................................ [ 48%]\n........................................................................ [ 72%]\n........................................................................ [ 96%]\n...........                                                              [100%]\n============================= slowest 5 durations ==============================\n12.24s call     tests/e2e/agents_ops/test_board_messages.py::test_renamed_parents_keep_message_identity_state_and_reply_routes\n10.67s call     tests/e2e/agents_ops/test_board_messages.py::test_v8_board_inbox_and_name_follow_session_membership\n9.62s call     tests/e2e/agents_ops/test_board_messages.py::test_cli_broadcast_is_persisted_and_returned_in_every_post_view[body-mixed-reply]\n8.26s call     tests/e2e/agents_ops/test_board_messages.py::test_cli_broadcast_is_persisted_and_returned_in_every_post_view[mixed-reply]\n8.24s call     tests/e2e/agents_ops/test_board_messages.py::test_cli_broadcast_is_persisted_and_returned_in_every_post_view[all-reply]\n======================== 299 passed in 98.52s (0:01:38) ========================"
    },
    {
      "job_id": "20261207T122820Z_7920dd8cceba_prepush",
      "name": "prepush",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 79.93,
      "log": "[local path]",
      "log_excerpt": "\ntests/e2e/agents_ops/test_agents_docs.py ............................... [ 15%]\n........................................................................ [ 53%]\n.......................                                                  [ 64%]\ntests/e2e/development/test_architecture_boundaries.py ....               [ 67%]\ntests/e2e/development/test_license_documents.py ........................ [ 79%]\n.......                                                                  [ 82%]\ntests/e2e/development/test_readme_layout.py ............................ [ 97%]\n.....                                                                    [100%]\n\n======================== 194 passed in 76.25s (0:01:16) ========================\nPre-push pytest exited 0 in 79.75s"
    }
  ]
}
