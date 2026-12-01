# PR #3058 の正式レビュー（round 1）: major 3件の修正

3件とも採用する。同じPR・同じbranchで修正してpushし、新しい完全HEADと検証結果を報告して `done` を返す。

## 指摘1: 再開や正式レビュー依頼が成功しても、処理済みの結果が未対応に残る

静的解析とメモリ上の実行検証。`pending()` は担当世代と `acknowledged` だけで判定し、`ack-worker-result --id` だけが対応済みを記録します。手動再開で次の系列に進んでも旧通知が残ることを実行で確認しました。`review-request` が成果を登録した後も同様に残ります。さらに、呼び鈴の案内先である `inspect-worker` は最新runを返し、`wait-worker` の `worker_results` は親全体の未対応一覧です。同じ子・workerの通知が複数あると、返されたrunに対応する通知IDが応答に示されません。対象の委任・系列・runを通知に結び付け、対応が確定した操作で該当する通知だけを閉じてください。既存の受入E2Eに、再開後に旧通知が消え、別系列の通知が残る確認を加えられます。 [通知の抽出とack](https://github.com/Motoki0705/tennis-lab/blob/8a727b941cc9d5e922026c4792853d6539518111/.agents/ops/parent/worker_notifications.py#L116) [レビュー依頼での成果登録](https://github.com/Motoki0705/tennis-lab/blob/8a727b941cc9d5e922026c4792853d6539518111/.agents/ops/parent/review_handoff.py#L119) [待機応答](https://github.com/Motoki0705/tennis-lab/blob/8a727b941cc9d5e922026c4792853d6539518111/.agents/ops/parent/worker_wait.py#L255)

## 指摘2: 監視サービスの起動失敗が終端通知から漏れる

メモリ上の実行検証。ワーカーが自動再開を宣言した後、`systemd-run` が監視サービスの起動を拒否すると、`run_worker()` は `Monitor.fail(..., unclaimed_only=True)` を呼びます。`error` は保存されますが、`terminal_notice()` が `monitor_started=True` を要求するため、通知は0件です。待機CLIを張っていない親には呼び鈴が届かず、次の `status` の未対応一覧にも現れません。受付後に監視プロセス自体が異常終了する経路も静的に確認しました。現状では `wait-worker` が生存確認の失敗を返すだけで、待機なしで終端を記録する処理がありません。既存の偽サービスを使い、受付前の拒否と受付後の異常終了で、失敗通知が1件だけ残ることを確認してください。 [起動失敗時の分岐](https://github.com/Motoki0705/tennis-lab/blob/8a727b941cc9d5e922026c4792853d6539518111/.agents/ops/parent/manual_workers.py#L1518) [通知の記録条件](https://github.com/Motoki0705/tennis-lab/blob/8a727b941cc9d5e922026c4792853d6539518111/.agents/ops/parent/worker_followup.py#L161) [監視プロセスの生存確認](https://github.com/Motoki0705/tennis-lab/blob/8a727b941cc9d5e922026c4792853d6539518111/.agents/ops/parent/worker_wait.py#L345)

## 指摘3: 掲示板名のない親では、確認済みのHerdr表示も自動更新されない

静的解析とメモリ上の実行検証。Herdrは掲示板名が未割当でも担当paneを表示でき、`parent display sync` はワーカー結果も反映します。一方、終端とackから呼ばれる `refresh_display()` は、掲示板に有効な名前割当がないと `not_configured` を返し、確認済みpaneの照合にも進みません。未対応行が出ないほか、手動syncで表示した行はack後も次のsyncまで残ります。担当世代と確認済みpaneを使って終端・ack時に更新し、既存の未割当表示テストと同じ条件で行の追加・削除を確認してください。 [自動更新の分岐](https://github.com/Motoki0705/tennis-lab/blob/8a727b941cc9d5e922026c4792853d6539518111/.agents/ops/parent/worker_notifications.py#L193) [名前なしでの表示契約を守る既存テスト](https://github.com/Motoki0705/tennis-lab/blob/8a727b941cc9d5e922026c4792853d6539518111/tests/e2e/agents_ops/test_herdr_labels.py#L695)

## 親の方針
- 指摘1（対応済みの条件）
  - 通知を、委任・系列・runに結び付ける。
  - 親がその系列の結果に対応した操作をしたら、該当する通知だけを自動で対応済みにする。対象の操作は、結果の取得（その系列のrunを返した `inspect-worker`・`wait-worker`）、`run-worker --resume`・`--replace-session`、`stop-worker`、そのworkerの成果での `review-request`。
  - `ack-worker-result --id` は、どの操作にも当たらない場合の明示手段として残す。
  - 呼び鈴の案内文と `wait-worker`・`inspect-worker` の応答に、対象runに対応する通知IDを示す。
- 指摘2: 監視サービスの起動拒否と受付後の異常終了でも、失敗の終端通知を1件だけ記録する。
- 指摘3: 掲示板名の有無に依存せず、担当世代と確認済みpaneで表示を更新する。
- レビューの要約にあった観察も確かめる: 別の `--state-dir` を使うagyのmerge進行で、配送結果が `awaiting_hook` から `route_unavailable` に変わる。
  - 意図しない挙動の変更なら、従来の結果に戻す。
  - 意図した変更なら、理由をPR本文に書く。
