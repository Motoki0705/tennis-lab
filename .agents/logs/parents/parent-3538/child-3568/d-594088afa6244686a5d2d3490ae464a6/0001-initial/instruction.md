# 子 Issue #3568: frontendをローカル実データAPIへ接続し、[local path]

## 目的・今回スコープ
親 Issue #3538 の合意更新（2026-12-06）に基づき、公開ドメインの取得を待たず **ローカル環境の V6 PostgreSQL + FastAPI へ frontend（`TENNIS_WEB_DATA_SOURCE=api`）を接続し、実際の試合を閲覧できる状態** を先行して完成させる。
※ 公開ドメイン（HTTPS トンネル実稼働・Vercel Production のドメイン紐付け）は人間のドメイン取得後に別ステップで接続するため、今回はローカル完結の疎通・認証・停止時表示・映像配信・`[local path]` 高速化・運用手順に集中する。**実試合データや選手個人情報は絶対に Git にコミットしない。**

## 具体的な作業内容
1. **frontend の `api` 読み先接続と型契約**:
   - `src/tennis_web/frontend/src/lib/data/` 等の API クライアントを、FastAPI（`[local path]`, `[local path]`, `[local path]`, `[local path]`, `[local path]`）へ完全に接続し、Next.js サーバー側のみから HMAC-SHA256 短期トークン付きで呼び出す。
   - OpenAPI（`src/tennis_web/backend/openapi.json`）と frontend 契約型の整合をテストで担保する。
2. **`[local path]` 読み込み遅延の改善（#3568 コメント記載の課題）**:
   - 現在 `[local path]` がページごとに統計入力を作り直して 1 ページ約 1.8 秒（3 ページで 7〜10 秒）かかっている問題を、backend 側の generation 単位キャッシュまたは効率的な取得経路で改善し、ローカル V6 DB で前後比較を計測する。
3. **取得失敗・再試行・ローカル backend 停止時の状態表示**:
   - ローカル PC / backend 停止時や `409 metrics_stale` 時に、クラッシュせず意味の伝わるメッセージと再試行ボタンを表示する。
4. **映像配信（Vercel 非経由の短期署名付き URL）**:
   - `[local path]` から期限付き署名 URL を発行・検証する backend 経路と、ポイント画面での再生 UI・期限切れ URL 拒否テストを実装する。
5. **ローカルでの実試合閲覧と E2E・手順整備**:
   - まとめ → 根拠ポイント → 映像へたどる流れ、認可拒否、backend 停止時表示を Playwright E2E で検証する。
   - `src/tennis_web/deployment/README.md` にローカル実試合閲覧の起動・停止・確認手順（および将来のトンネル・Vercel 接続手順）を最新化する。

## 検証・引き渡し条件
- 変更箇所の Python 単体/統合テスト、frontend の `npm test`・`npm run lint`・`npm run typecheck`・`npm run build` / `build:demo`、Playwright テスト、pre-commit、規約テスト（必要なら `tl parent-local-jobs start`）を通す。
- `Closes #3568` ではなく、今回はローカル先行完了として `Refs #3568`（または全受入条件のうち Vercel Preview 実疎通以外を満たした旨を明記。Issue クローズ判断は親が行う）とし、ready PR を作成・push して PR 番号・完全 HEAD・検証結果を `PARENT_RESULT`（`state: "done"`）で報告する。
