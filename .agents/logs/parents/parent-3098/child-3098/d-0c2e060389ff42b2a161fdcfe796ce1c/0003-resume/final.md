正式レビューのmajor 2件を修正し、同じブランチ `codex/parent-3098-issue-3098-primary` にpushしました。修正内容・検証結果・実データの再集計をPR本文に反映しました。 [PR #3108](https://github.com/Motoki0705/tennis-lab/pull/3108)

- 最後の宛先が返信・ackすると、同じ差分でバッジが減り、投稿が「応答済み」の履歴に移ります。
- 遅れて届いたスタンプ応答でも引退後の表示が保たれ、新規投稿・返信の本文は保存成功時に表示されることを確認しました。

対象テスト23件（Chromium 1件を含む）、pre-commit、push前の規約テスト115件（全体60.21秒）が通過しました。稼働DBの投稿・返信210件を読み取り専用で再集計し、応答待ちは対応5件・履歴33件、配送の問題は対応16件・履歴39件でした。

HEAD `51d8f8623cde9b7bb628cb3b8dc1a6489b2eabc5`

新HEADのCIは実行中です。CI完了と本番反映後の画面確認は親へ引き渡します。 [CI run](https://github.com/Motoki0705/tennis-lab/actions/runs/46690268376)

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}