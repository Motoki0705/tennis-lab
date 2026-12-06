# PR #3669（#3665 サーブ分析タブ）正式レビュー round 1 指摘3件への対応

以下の round 1 major 指摘3件すべてに対応し、ローカル検証（単体・Playwright・lint・typecheck・build:demo・pre-commit・規約テスト）を通して同じブランチ `codex/parent-3538-issue-3665-primary` へ push し、完全 HEAD と検証結果を `PARENT_RESULT`（`state: "done"`）で報告してください。

## 指摘事項と対応方針

1. **統計カードの初期表示に球速以外の件数と注記が残る**
   - `serve-statistics.tsx:26` と `:60` で、折りたたみを閉じているときは代表スカラー値（平均球速など）のみを表示し、第1・第2・番号不明の本数や「参考」注記は折りたたみ詳細の内側へ移す。
   - `tests/browser/serve.spec.ts:14` を「閉じた状態では代表値のみ見え、詳細を開くと本数・注記を確認できる」契約へ更新する。

2. **統計カードの根拠から対応するポイントにたどれない**
   - `serve-statistics.tsx:65` の「コース・打ち方・根拠」詳細内に、そのカード条件（例: アド・失点、コース別等）に該当するサーブから対応ポイント画面（`[local path]`）へ直接遷移できる導線を設ける（軌道欠測のサーブも含めて対応ポイントが分かるようにする）。
   - 既存の遷移テスト（`serve.spec.ts`）で、カード詳細から対応サーブのポイントが開くことを検証する。

3. **同じデモ試合に食い違うサーブ軌道が残る**
   - `[local path]`（`lib/viz3d/synthetic/serves.ts`）もデモのサーブ行（`lib/demo/serve-analysis.ts`）と `serveItem` を共通で使うように統一し、同じ `demo-001-p1` 等で食い違いが起きないようにする。
   - 描画上限テスト等の専用入力は独立したテスト fixture へ分離する。

## 引き渡し条件
- 変更箇所の単体テスト・Playwright テスト・`lint`・`typecheck`・`build:demo`・pre-commit・規約テスト（必要なら `tl parent-local-jobs start`）を通す。
- push 後に修正 HEAD と各指摘の対応・検証結果を `PARENT_RESULT`（`state: "done"`）で報告する。
