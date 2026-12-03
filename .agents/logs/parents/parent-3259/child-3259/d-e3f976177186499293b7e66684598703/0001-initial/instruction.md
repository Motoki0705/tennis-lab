# 担当: 手動runの終了通知漏れと自動再開上限の累積を直す（#3259 の C・D の確認済み不具合）

#3259 本文の「既存の観測記録：#2702」1・2節が原因分析。親がorigin/main（47593f9）で再確認し、どちらも未修正だった:
- `.agents/ops/parent/worker_followup.py` の `terminal_notice()` は `monitor_started or wait is not None` のときだけ通知を作る。手動起動の `reserve()` は `monitor_started=False`、`finish()` は `done` で `wait=None` にするため、待機を宣言せず `done`・`needs_parent`・`runtime_failed`・`error` で終わった手動runには終端通知が作られない。
- `reserve()` は手動起動でも前のfollow-upの `resumptions` を引き継ぎ、`worker_monitor.py` は `len(resumptions) >= RESUME_LIMIT` で `needs_parent(automatic_resume_limit)` にする。`resumptions` が「消費済みイベントの重複防止」と「無監督の自動再開回数」の2役を兼ねている。

## 期待動作
1. 手動親が起動したrun（初回・`--resume`・`--replace-session`、待機宣言の有無を問わない）が終端状態で終わったら、担当session・generationへ終端通知が一度だけ記録・配送される。自動再開系列の終端通知（#3043）、`wait-worker`・`inspect-worker`・`ack-worker-result` による対応済み処理、`worker_result_id` の照合と重複しない（同じrunに通知が2件できない、既存の自動系列の通知IDを変えない）。自律親（`row["dispatch"]`）・担当外session・旧generationには配送しない現行の境界を維持する。
2. 自動再開の上限は「親が最後に手動で起動・再開してからの無監督の自動再開回数」に対して数える。親の手動起動（`run-worker` の初回・`--resume`・`--replace-session`）で予算が回復する。消費済みイベントの集合は委任の全期間で保持し、リセット後も同じCI/queue/localイベントで再開しない。旧形式の記録（`resumptions` だけを持つfollow-up）を読めること、自動再開の暴走防止（無監督で10回を超えない）を維持する。
3. `.agents/skills/parent-session/references/workers.md` の48行目付近（手動親への呼び鈴の説明）と97行目付近（「再開は担当ごとに10回まで」）、`.agents/ops/parent/README.md` のワーカー終端通知の節を、実装後の挙動に合わせて直す。同じ事柄を2か所に書かない。

## 進め方・判断の範囲
- 状態のフィールド追加・既存フィールドの意味分離など方式は担当範囲で決めてよい。ただし `public_view` の `auto_resumes` など外部に見える項目の意味を変える場合は互換性を説明する。
- まず現行コードで両方の不具合を再現する回帰テストを書き（修正前に失敗することを確認）、それから直す。テストは tests/README.md の方針に沿い、既存の `tests/` 配下の parent CLI テスト（worker_followup・worker_monitor・worker_notifications 周辺）を再利用する。競合条件（同時再開、旧generationのイベント、重複通知、capacity_blocked で戻した `defer_capacity`）も守る契約として含める。
- 実運用中の他の親が同じruntimeを使っている。データ移行が必要な変更は避け、既存のstate.jsonをそのまま読めるようにする。
- 範囲外: 停滞検知・Watchdog・永続イベント基盤の新設（別担当が調査中）、training queue、正式レビュー。

## 成果
- PR（ready、本文は日本語、`Refs #3259`。`Closes` は書かない）。PRに受入条件ごとの証拠（修正前に失敗し修正後に通るテスト名、実行結果）を書く。
- 最終報告: PR番号、完全なHEAD、検証結果、互換性上の注意、未確認事項。
