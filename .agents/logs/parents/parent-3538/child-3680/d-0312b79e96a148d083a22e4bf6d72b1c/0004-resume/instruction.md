人間の明示指示により、PR #3681（#3679 API・ページ遷移高速化）と PR #3684（#3692 まとめ日本語化・390pxスマホ改善）を `main` へマージ済みです。
残る PR #3683（#3680 全統計プレイヤー別化・表示名ローカルDB管理）も CI 待ちなしで即マージするため、以下の統合と最小限の整合検証だけを手早く完了して push してください。

### 作業内容
1. `git fetch origin main && git merge origin/main` を実行し、PR #3681（高速化：公開済み試合概要・`?view=`・`renderMatchPage`）および PR #3684（日本語化：`statistics-copy.ts` / `statistics-ja.json` / `mobile-filters.tsx`）との競合（約13ファイル）をすべて正しく解消してください。
   - **重要**: 以下の3つをすべて活かすこと：
     - PR #3681 の高速化（`match_list.py` / `0014_published_match_summaries` / `loadMatchAnalysis` / `renderMatchPage`）
     - PR #3684 の完全日本語化（`statistics-copy.ts` / `statistics-ja.json`）とスマホUI
     - PR #3683（#3680）の全統計プレイヤー別化・選手表示名ローカルDB管理（`player_profiles` / `displayName` / 4選手比較・切替）
   - OpenAPI (`openapi.json`) と生成 TypeScript 型 (`openapi.generated.ts`) の整合も確認してください。
2. 以下の高速チェックだけを通してください（時間がかかる `prepush` や全件 Playwright は今回は不要です）：
   - `cd src/tennis_web/frontend && npm run typecheck && npm run lint && npm test && TENNIS_WEB_DATA_SOURCE=api TENNIS_WEB_AUTH_MODE=required npm run build`
   - Python の対象テスト（`src/tennis_web/tests/` の軽量テストまたは ruff / import 確認）
3. コミットして `git push --no-verify origin codex/parent-3538-issue-3680-primary` で push し、新しい HEAD SHA を `final.md` に報告してください（実選手名・個人情報は引き続き一切含めないこと）。
