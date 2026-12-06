先ほど PR #3669（#3665 サーブ分析タブ）が `main` にマージされました。
ご指摘の通り、PR #3671 を `main` へ統合するために以下の最新 `origin/main` 取り込みと整合対応を行い、push まで完了してください。

### 作業内容
1. `git fetch origin` のうえ `origin/main` をブランチ `codex/parent-3538-issue-3568-primary` へマージする。
2. `package.json` のテストコマンド競合を解消する（#3669 で追加されたサーブ関連テストと、#3671 のテストの両方が活きるようにする）。
3. #3669 で追加されたサーブ分析のデータ取得（`src/tennis_web/frontend/src/lib/data/` 配下の `serves` 等）を、PR #3671 で統一した新しい生成 OpenAPI クライアント（`readBackend` 経路）へ接続し、`fetchBackend` 削除と矛盾しないようにする。
4. lint / typecheck / 単体テスト（サーブ含む） / Playwright（サーブ・ポイント・実V6再生） / 両構成ビルド / prepush を再確認して push する。
5. 新しい HEAD SHA と検証結果を `final.md` に報告する。
