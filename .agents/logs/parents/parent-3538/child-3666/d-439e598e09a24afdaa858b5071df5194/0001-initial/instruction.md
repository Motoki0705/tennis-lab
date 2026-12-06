# ポジショニング分析タブを作り、#3611のAPIデータと#3613の3D部品を接続する

## 目的・作業範囲
`main` に取り込み済みの **#3611（ポジショニング分析データ・API）** と **#3613（3D可視化部品 `PositionView`）** を接続し、選手向けのポジショニング分析タブを実装する。

## 具体的な作業内容
1. **タブ登録とルーティング**:
   - `src/tennis_web/frontend/src/lib/navigation/analysis-tabs.ts` の `ANALYSIS_TABS` にポジショニング分析タブを登録し、`src/tennis_web/frontend/src/app/matches/[matchId][local path]` を実装する。
2. **契約型・データ取得・デモ対応**:
   - `#3611` の API 契約（`src/tennis_web/backend/openapi.json` および `[local path]` の 500 行ページング・集計世代・欠測理由、ゾーン割合セル）に整合する frontend 契約型・ページ結合ローダー・デモ生成器を実装する。
   - ページ間の世代不一致や契約違反はサイレントに無視せず明示エラーとする。
3. **UI と 3D 部品統合**:
   - `#3613` の `PositionView`（点・密度・点と密度、得点/失点比較、WebGL なし 2D フォールバック、`adapters.ts`）をポジショニング分析画面へ組み込む。
   - 3局面（サーブ打点時・打球打点時・ポイント終了時）の切替とゾーン割合の表示を整備する。選手向け表示は簡潔な1スカラー主表示＋詳細折りたたみ/ツールチップの方針を意識し、過剰な区間幅・バッジ羅列を避ける。
   - 選択した位置から `[local path]` へ遷移できる根拠リンクを接続する。
   - 選択UIは `src/components/controls/segmented.tsx` の共通 `Segmented`（`radiogroup`）を使用する。
4. **テストとドキュメント**:
   - 単体テスト（契約・ページング結合・アダプタ・ナビゲーション登録）および Playwright E2E テスト（PC 1440px / SP 390px、局面切替、キーボード操作、ポイント画面遷移）を追加する。
   - `src/tennis_web/frontend/README.md` を更新する。

## 検証・引き渡し条件
- `npm test`・`npm run lint`・`npm run typecheck`・`npm run build:demo`・Playwright テスト・pre-commit・規約テストを通す。
- 対象子 Issue を `Closes #3666` で閉じる ready PR を作成・push し、PR 番号・完全 HEAD・検証結果を `PARENT_RESULT`（`state: "done"`）で報告する。
