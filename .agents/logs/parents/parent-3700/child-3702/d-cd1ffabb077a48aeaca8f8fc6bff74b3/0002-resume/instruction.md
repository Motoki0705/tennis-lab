PR #3705 の正式レビュー（run parent-3700-add5ecb9ca714b53ba433d39b3a398b6、対象HEAD ae39e590a4532babdd747992470da6fea750fadb）でmajorが1件ありました。親はこの指摘を採用します（受入条件2「対象PRがマージ済みのrunも含む」に該当）。同じPRで対応してください。直し方は任せます。

## マージ済みの記録専用PR #2829 の進行を完了できない

実行検証。実stateの写しには、再開先が `ci_wait` でクローズ対象Issueを持たない記録専用PR #2829 が残っています。マージコミット `d648f56c9` がmainにあることをGitで確認しました。保存済みstateとマージ済みの模擬GitHub応答を使い、`merge-continue` の証拠再照合が `PR is no longer open` で止まり、`merge-confirm` もクローズ対象Issueを必須とするため拒否することを再現しました。静的照合では、`merge-rebind` も保存済みのマージ意図がないため拒否します。現行の回帰テストが扱うのはクローズ対象Issueを持つ通常PRです。担当親が再マージを行わずに、この記録専用PRのマージ結果を照合して進行を完了できる経路と回帰テストが必要です。

参照（レビュアーが示した箇所）:

- 継続時の証拠照合 `.agents/ops/review/knowledge_progression.py` 351行付近（HEAD ae39e590a）
- マージ後確認の登録条件 `.agents/ops/review/post_merge.py` 30行付近（HEAD ae39e590a）

返してほしいもの: 修正commitと新しい完全HEAD、この指摘を再現する回帰テストの結果、実stateの写しに対する候補検査の再確認。指摘に同意できない点があれば理由を返してください。
