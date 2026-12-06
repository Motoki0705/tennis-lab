# サーブ分析タブを作り、#3610のAPIデータと#3613の3D部品を接続する

## 目的・作業範囲
`main` に取り込み済みの **#3610（サーブ分析データ・API）** と **#3613（3D可視化部品 `ServeView`）** を接続し、選手向けのサーブ分析タブを実装する。

## 具体的な作業内容
1. **タブ登録とルーティング**:
   - `src/tennis_web/frontend/src/lib/navigation/analysis-tabs.ts` の `ANALYSIS_TABS` にサーブ分析タブを登録し、`src/tennis_web/frontend/src/app/matches/[matchId][local path]` を実装する。
2. **契約型・データ取得・デモ対応**:
   - `#3610` の API 契約（`src/tennis_web/backend/openapi.json` および `[local path]`、サーブ関連指標セル）に整合する frontend 契約型・データローダー・デモ生成器を実装する。
   - ページング・世代照合・欠測理由の扱いを契約どおりに検証し、サイレントなデータ欠落を防ぐ。
3. **UI と 3D 部品統合**:
   - `#3613` の `ServeView`（4パネル比較：デュース/アド×得点/失点、重ね表示、WebGL なし 2D フォールバック、`adapters.ts`）をサーブ分析画面へ組み込む。
   - 選手向け表示は簡潔な1スカラー主表示＋詳細折りたたみ/ツールチップの方針を意識し、過剰な区間幅・バッジ羅列を避ける。
   - 選択したサーブから `[local path]` へ遷移できる根拠リンクを接続する。
   - 選択UIは `src/components/controls/segmented.tsx` の共通 `Segmented`（`radiogroup`）を使用する。
4. **テストとドキュメント**:
   - 単体テスト（契約・アダプタ・ナビゲーション登録）および Playwright E2E テスト（PC 1440px / SP 390px、キーボード操作、ポイント画面遷移）を追加する。
   - `src/tennis_web/frontend/README.md` を更新する。

## 検証・引き渡し条件
- `npm test`・`npm run lint`・`npm run typecheck`・`npm run build:demo`・Playwright テスト・pre-commit・規約テストを通す。
- 対象子 Issue を `Closes #3665` で閉じる ready PR を作成・push し、PR 番号・完全 HEAD・検証結果を `PARENT_RESULT`（`state: "done"`）で報告する。
