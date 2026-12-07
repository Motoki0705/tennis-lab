PR #3764 の正式レビュー（run parent-3700-8c9ca0d349c5472e9e2dc7b9b14e5cfb）の blocker B1〜B5 の修正の続きです。修正ループが検証待ちからの再開も回数に数えて上限に達したため、親から直接続きを依頼します（この不具合は別の子で対応中です）。

## 現在の状態（親の確認）

- あなたのworktreeにローカルcommit 9fa4564f3fbf66c1a96e58a5102229ecb1793e35「Resolve parent guidance review blockers」があり、未pushです。
- 待っていた検証ジョブ `20261207T133054Z_baef1c0b2efa_parent-guidance-review-regression` は終了しました: 2 failed, 287 passed（523.88秒）。失敗は `tests/e2e/agents_ops/test_worker_followup.py::test_queue_deduplicates_events_and_stops_at_the_resume_limit[False-11-automatic_resume_limit]` と `…::test_worker_operations_acknowledge_only_the_bound_series[review-request]` です。ログは `[local path]`。
- その後 main に PR #3768（修正ターン後の再開、同じ子の2本目のPR、直送の台帳競合の再試行）が入りました。必要なら取り込んでください。

## 依頼

- 失敗2件の原因を確かめて直し、B1〜B5 の修正を完了してpushしてください。
- 検証ジョブを待つ場合は、この依頼の中で完了まで待ち、pushしてから報告してください。
- 最終報告に、指摘ごとの対応表（修正commitと回帰テスト、または根拠を示した異議）、新しい完全HEAD、検証結果を入れてください。親が報告を照合して、同じレビューのまま続行します。
