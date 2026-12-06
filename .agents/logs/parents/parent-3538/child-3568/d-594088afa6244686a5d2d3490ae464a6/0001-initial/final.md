#3568 のローカル先行分を実装し、ready PRを作成しました。CIは起動済みです。 [PR #3671](https://github.com/Motoki0705/tennis-lab/pull/3671)

- ローカルV6で、まとめ・コート分析・ポイント画面を確認しました。まとめからポイントを開き、配信元から映像を直接再生できました。署名の期限切れと同意撤回後は取得が拒否されました。
- `[local path]` は236件の取得を3リクエストから1リクエストに減らし、中央値を **5.64秒から1.59秒** に短縮しました。行順・集計世代・カバレッジの一致を確認しました。
- 接続拒否と `409 metrics_stale` の表示から、再試行で同じ試合に戻れました。 [起動・停止・バックアップ・復旧手順](https://github.com/Motoki0705/tennis-lab/blob/7b7a9d2b345b94171ed582d60d1ba79c92f6aaca/src/tennis_web/deployment/README.md)

Python 45件、frontend単体158件、起動時検査6件、Playwright 12件、両構成のビルド、lint・型検査、pre-commit、規約テスト358件が通過しました。実試合データと画面記録はローカルに保管しています。

公開HTTPSトンネルとVercel Previewの疎通はドメイン取得後の確認項目です。ローカル検証には試験用セッションを使用し、実Google OAuthログインは未確認です。

ブランチ `codex/parent-3538-issue-3568-primary`  
HEAD `7b7a9d2b345b94171ed582d60d1ba79c92f6aaca`

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}