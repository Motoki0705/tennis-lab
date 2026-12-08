正式レビューの指摘1〜6を修正し、同じready PRへpushしました。#3703を取り込み、親CLIの手順書3ファイルの競合も解消しました。指摘ごとの対応と検証結果はPR本文に記録済みです。[PR #3708](https://github.com/Motoki0705/tennis-lab/pull/3708)

- Branch `codex/parent-3700-issue-3704-primary`
- 完全HEAD `00ec46aba83e4eed7f3347fac1697dc2391dc279`

| 指摘 | 対応 | コミット | 回帰テスト |
|---|---|---|---|
| 1 | 修正。継続の起点を `--result-id` で固定し、後続runの終了後に同じ依頼を再送しても元の起動結果を返す。 | `95ec5ae18` | `test_delegate_returns_on_start_and_receive_delivers_once[codex]`、`test_managed_continuation_replays_startup_after_worker_ends` |
| 2 | 修正。自律親の継続予約と起動情報を一緒に保存し、台帳競合後も一度だけ起動する。初回予約はターン確定前に保存する。 | `95ec5ae18`、`dab8fd845` | `test_managed_continuation_replays_startup_after_worker_ends[True]`、`test_oversized_worker_instruction_is_refused_before_its_turn_is_saved` |
| 3 | 修正。未起動の取消後、同じ `delegate` で新しいrunを起動できる。 | `95ec5ae18` | `test_cancel_unstarted_launch_closes_log_and_retries_same_delegation` の2ケース |
| 4 | 修正。通知記録のない既存runを、終了と回収の証拠が揃った時点で一度だけ受領する。 | `95ec5ae18` | `test_receive_registered_legacy_run_once`、`test_unverified_registered_run_is_not_received` |
| 5 | 修正。自律親の起動記録が欠落した場合も、担当親が復旧イベントを受領できる。 | `95ec5ae18` | `test_receive_managed_missing_startup_from_own_runtime` |
| 6 | 修正。旧待機実装と試験専用入口を削除し、ソケット同期を使う回帰を公開 `receive-worker` へ移した。 | `95ec5ae18`、`dab8fd845` | `test_receive_latest_terminal_run_without_holding_mutation_locks` の3ケース、`test_receipt_cannot_acknowledge_after_handoff_to_the_same_session`、`test_failed_output_leaves_the_same_result_unreceived` |

修正前に指摘1〜5の7ケースと指摘6の旧テスト3ケースの失敗を再現しました。最終HEADでは回帰 **284件**（347.78秒）、規約 **418件**（316.36秒）、pre-commit、実機systemdの隔離試験1件が通過しました。

実stateの写し（親台帳91件・進行306件）に対する `runtime.verify --json --board-migration-protocol 1` は最終HEADで通過しました（17.545秒）。検査前後で写しのファイル件数とSHA-256が一致しています。指摘7の実Issueと実ワーカーを使う確認は、マージと世代有効化の後に親が行います。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}