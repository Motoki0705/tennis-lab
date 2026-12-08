PR #3684（まとめ「数字で比べる」日本語化・理由コード日本語化・390pxスマホ操作性改善）の第1回正式レビュー（run `parent-3538-ef06cb7c9b504b7c8302f74048078a8f`）で出たコード・テスト側の major 指摘2件を修正し、検証・prepush・push まで完了してください。
（※3件目の「人間による実画面レビューの受入記録」は親側で先行子Issue分割により整理します。）

### 修正項目（2件）

1. **APIが返す算出不可理由の翻訳漏れ解消と回帰テスト追加**
   - `statistics_inputs.py:865` がスコア状態から組み立てる理由（`score_multiple_points`, `score_not_point` 等）がレジストリに未登録で、「理由の詳細を表示できません。」にフォールバックしてしまっている。
   - **修正**: `statistics_inputs.py` 等がスコア状態やクリップ状態から組み立てる理由コードをすべて単一レジストリへ登録し、実際に生成・投影された理由の翻訳漏れを検出する軽量な回帰テストを `test_statistics_copy.py` 等に追加してください。

2. **既存ショット・サーブ E2E テストの更新と全通過確認**
   - 表示文言の日本語化により、`tests/browser/screens.spec.ts:450`（ペアBバックハンド・ネット前の集計詳細）と `tests/browser/serve.spec.ts:84`（ポイント19第1サーブの軌道なし理由とポイントリンク）が旧文言を期待して失敗している。
   - **修正**: 既存テストケースを新しい日本語表示契約に合わせて更新し、算出不可の理由を開けることと、軌道がなくても理由とポイントへのリンクが表示されることを検証してください。`screens.spec.ts` と `serve.spec.ts` を含むデモ Playwright 全件を通して確認すること。

### 完了条件
- 上記2件の修正とテスト追加。
- Python テスト（`test_statistics_copy.py` 等）、frontend 単体テスト、Playwright 全件（`screens.spec.ts`, `serve.spec.ts` 含む）、lint、型検査、API・デモ両構成ビルド、pre-commit、prepush を通過させ、`codex/parent-3538-issue-3567-primary` へ push すること。
- 新しい HEAD SHA と検証結果を `final.md` に報告すること。
