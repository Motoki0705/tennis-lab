正式レビューの major 3件を修正し、サーブ分析と OpenAPI クライアントを含む `origin/main` を取り込みました。 [PR #3670](https://github.com/Motoki0705/tennis-lab/pull/3670)

- サイドバー登録を `showInSidebar` に統一し、両方の分析タブへの導線を確認しました。
- 位置ローダーを生成クライアントに移行しました。合成応答で500行ページング、HTTP 409 `metrics_stale`、ページ間の世代不一致を確認しました。
- 描画件数・観測品質・欠測理由・密度の注記を「表示の内訳」に収めました。PC・SP で初期表示、展開、ポイント遷移を確認しました。

単体テスト174件、対象 Playwright 10件、lint、型検査、API・デモ両ビルド、pre-commit が成功しました。

ブランチ `codex/parent-3538-issue-3666-primary` の修正 HEAD は `5d25f9ea2ee8fab97c8cb96f76cc06adefc1c244` です。規約テストを独立ジョブに投入しました。成功確認後に同じ HEAD を push し、PR に検証結果を追記します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261206T045632Z_b70d53e4213e_prepush"]}}