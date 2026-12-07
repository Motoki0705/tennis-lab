# 正式レビュー major 5件の修正（PR #3380、同じbranch・同じPRへpush）

5件とも採用する。いずれも #3377 の受入条件（終端の回収、未送信通知の再配送、担当世代の照合、待機対象の表示）の範囲内の欠陥。各指摘の詳細と参照箇所は PR #3380 の正式レビューのコメント（run parent-3259-649fc10bc8f846bd968b4b4c7ea7b578）にある。修正前に失敗する回帰テストを先に書く。

1. **監視の終了処理が先に終端を書き、中断した自動再開を回収できなくなる。** 自動再開の runner が結果と `final.md` を保存した直後に monitor が落ちると、`ExecStopPost`（worker_monitor.py:508付近）が `error` と通知を先に保存し、`recover_followup` は `ACTIVE` の記録しか回収しない。`waiting` 中に monitor が落ちた場合も、`needs_parent` の経路に入らない。`ExecStopPost` と CLI の回収が同じ終了・回収判定を使い、どちらが先に動いても同じ終端・同じ結果IDに収束するようにする。既存の `killed-after-ready` テストの期待値を変える場合は理由をPRに書く。両方の順序を注入するテストで確認する。
2. **起動前の容量拒否を保存した直後に中断すると、予約が残る。** runner が `capacity_blocked` と回収完了を保存し、呼出元が `rollback_launch` の前に落ちると、回収は `capacity_refusal(result)` で即座に戻り、`cancel-worker-launch` も拒否される。follow-up が `running` のまま手動再開を妨げ、自動再開ではイベントの消費記録も残る。確認済みの起動前拒否を、既存の差し戻し（#3364 の `reject_reserved_launch`）に回収経路から接続する。保存直後の中断から、予約とイベント消費を一度だけ戻せることを確認する。
3. **更新前に未送信が確定した通知が、経路の復帰後も再配送されない。** #3364 の形式では、経路がなく送信に入らなかった `route_unavailable` の通知に `delivery.retryable` がない。新しい `reconcile`・`_send` は `retryable is True` を要求するため、旧形式の未対応通知は経路を復旧しても届かない。旧形式でも未送信を証明できる状態（`route_unavailable` など）は既存IDのまま再配送する。旧形式の `notification_uncertain` は未対応として残す。旧形式の記録を使ったテストで確認する。
4. **旧世代の待機プロセスが、引き継いだ通知を対応済みにできる。** `wait-worker` が旧世代で終端結果を読んだあと、自動 ack の前に同じ session ID で `handoff --accept` が成立すると、旧プロセスが新世代の未対応通知を消せる（cli_impl.py:779付近、worker_notifications.py:373付近）。結果を読んだ時点の担当世代を ack の更新条件に含める。照会と ack の間に同じ session ID での実際の引継ぎを挟むテストで確認する。
5. **自動再開が枠を待っている間も、後続未登録と同じ案内を出す。** monitor が `resuming` を保存しても、実行枠が空くまで次の `run_dir` は作られない。その間に直前のrunを `--after-run` に指定すると、`wait_target` が `successor_unregistered` を出して `--after-run` を外すよう案内する。自動再開の枠待ち（`resuming`）を別の状態として表示し、待機を続ける。既存の枠待ちE2E（test_worker_followup.py:724付近）で `resuming` の区間を同期して確認する。待機の継続、終了値、stdout が単一のJSONであることは維持する。

各指摘への対応（どのコードとテストが解消するか）を、PR本文の「レビュー指摘への対応」に追記する。稼働中の親のstateには触れない。変更箇所の回帰テストと規約テストを通してからpushする。最終報告: 新しい完全なHEAD、各指摘への対応、検証結果。
