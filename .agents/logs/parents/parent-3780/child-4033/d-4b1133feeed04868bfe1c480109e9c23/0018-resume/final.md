同じコマンドでの実データ再開は終了値0、882.330秒でした。目録を再利用し、`statistics/reviewed_sequence/statistics.json` を生成しました。AIのみの参照との差は `complete` 297件（+202）、`partial` 467件（+239）、`unavailable` 2,476件（−333）です。

人のレビュー3件を保存し、統計では既定の信頼度条件で2件の終了原因を採用しました。1件は信頼度 `medium` のため保留です。公開試合の変更は `SHA256SUMS` のレビュー1行に限られ、元の試合と作業コピーのレビューは変更されませんでした。専用DBの片付けも確認しました。

main を取り込み、[PR #4126](https://github.com/Motoki0705/tennis-lab/pull/4126) の基底を main に変更しました。版の変更後に分析だけを続ける手順をREADMEに追記し、更新版の検証を独立ジョブに登録しました。結果受領後、実装PRと記録PRを更新し、#4101 と重なっていた採番を振り直します。

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261210T032611Z_de6407126df8_issue-4033-main-verification"]},"pr":4126,"head":"21e2b5a8b601af27a146942a4248ad8b45ab8dbd","verification":[{"status":"passed","summary":"同一コマンドで再開し、終了値0でreviewed_sequenceの3240セルを生成。元試合と公開シーンの変更なし。レビューのチェックサム1行を更新"},{"status":"passed","summary":"人のレビュー3件を来歴に保存。高信頼の2件を統計に採用し1件を保留。専用DBの片付けを照合"},{"status":"not_run","summary":"main取り込みとREADME更新後のローカル版96146ed06e8388f3c3e789048edf0c54ccdd429cの検証を独立ジョブに登録し、結果待ち"}]}