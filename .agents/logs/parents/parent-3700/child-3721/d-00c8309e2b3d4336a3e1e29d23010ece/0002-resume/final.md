#3721 を実装し、[PR #3725](https://github.com/Motoki0705/tennis-lab/pull/3725) を ready で作成しました。

CLI は blocker を作成ワーカーの同じセッションへ渡し、全件の対応が確定すると新しい HEAD のマージ前検証へ進みます。親は `receive-worker` で異議・保留理由・対応表・マージ結果を受け取れます。自動修正はPRごとに同じレビュー内で最大3ターンです。

ローカルテスト131件とpush前の規約テスト195件が合格しました。関連E2E一式のうち106件が合格し、旧通知形式を期待していた残り2件も修正後の再実行で合格しました。pre-commitと、実環境から複製した進行記録307件の互換性検査も通過しました。実レビュアー・実ワーカーの起動は0回です。

ブランチ `codex/parent-3700-issue-3721-primary`  
HEAD `e2f62e9637a6750f9b11ca04bedd19a0bfb262ae`

PARENT_RESULT {"schema_version":2,"state":"done","wait":null,"pr":3725,"head":"e2f62e9637a6750f9b11ca04bedd19a0bfb262ae","verification":[{"status":"passed","summary":"進行・修正報告・受領のローカルテスト131件が合格"},{"status":"passed","summary":"関連E2E一式108件のうち106件が合格し、旧通知と受領キーの期待値を修正後に残り2件が合格"},{"status":"passed","summary":"対象HEADでpush前の規約テスト195件とpre-commitが合格"},{"status":"passed","summary":"対象HEADで実環境から複製した進行記録307件とCLIエントリ49件のruntime.verifyが合格"}]}