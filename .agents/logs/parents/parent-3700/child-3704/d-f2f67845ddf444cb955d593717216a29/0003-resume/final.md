[PR #3708](https://github.com/Motoki0705/tennis-lab/pull/3708) の指摘1〜6を、同じブランチのローカルコミット `95ec5ae18e59f6f6d21639ceb4d75ed0ff00ec95` で修正しました。規約テストと関連ファイル全体の回帰を確認してからpushします。

| 指摘 | 対応 | 回帰テスト |
| --- | --- | --- |
| 1 | 修正。継続には結果IDを必須にし、後続ターンの終了後に同じ依頼を再送しても起動記録を再利用 | `test_delegate_returns_on_start_and_receive_delivers_once[codex]`、`test_managed_continuation_replays_startup_after_worker_ends` |
| 2 | 修正。自律親の新規予約と準備済みターンを同時に保存し、競合後も1件だけ起動 | `test_managed_continuation_replays_startup_after_worker_ends[True]` |
| 3 | 修正。取消記録を照合し、同じ依頼を新しいrunで再試行 | `test_cancel_unstarted_launch_closes_log_and_retries_same_delegation` |
| 4 | 修正。通知のない旧runも、終了と回収を確認して一度だけ受領 | `test_receive_registered_legacy_run_once` |
| 5 | 修正。起動結果欠落のイベントを、同じ担当親が受領できる | `test_receive_managed_missing_startup_from_own_runtime` |
| 6 | 修正。旧待機実装と試験専用入口を削除し、待機・引継ぎ・再受領の回帰を公開CLIへ移行 | `test_receive_latest_terminal_run_without_holding_mutation_locks`、`test_receipt_cannot_acknowledge_after_handoff_to_the_same_session`、`test_failed_output_leaves_the_same_result_unreceived` |

レビュー対象HEADでは、指摘1〜5の7ケースと旧待機の3ケースが失敗しました。修正後は対象の回帰、pre-commit、実機のsystemdを通す隔離試験が通過しました。新しいHEADで実stateの写しを再検査し、親台帳91件・進行306件を含む `runtime.verify` が15.646秒で合格しました。[PRの検証記録](https://github.com/Motoki0705/tennis-lab/pull/3708#issuecomment-7476924138)

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261207T085509Z_10ba5316977a_3704-major-prepush","20261207T085509Z_8c1aa514cd5e_3704-major-regressions"]}}