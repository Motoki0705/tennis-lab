# #3103 続きの指示（規約テストの失敗を直して、PR を作る）

push 前の規約テスト（job `20261201T092712Z_984cbf6639c2_issue-3103-prepush`）が、1件だけ失敗しました（1 failed, 276 passed）。

```
FAILED tests/e2e/development/test_architecture_boundaries.py::test_tennis_scene_does_not_reexport_imported_symbols
src.tennis_scene.analytics.point_outcome.rules.CourtSide: use src.utils.tennis_scoring.CourtEnd directly
```

## やること
1. `rules.py` の `CourtSide` の再エクスポートをやめます。利用側は `src.utils.tennis_scoring.CourtEnd` を直接 import します。別名の shim は残しません。
2. 関係するテストと pre-commit を通してから、規約テストを実行し直します。前回と同じくローカルジョブで実行してかまいません。その場合は job ID を `kind: "local"` で宣言して終了します。通過を確認したターンで、次の 3 に進みます。
3. 通過したら push し、PR を作ります。
   - `--base main`、ready、本文は日本語。`Closes #3103` を書きます。
   - 本文に書くこと
     - 変更前の監査表（最終報告の表と、`outputs/issue-3103/audit-and-test-plan.md` の要点）
     - 契約の設計の要点
     - 規則の出典の対応（プロファイルの版と条項）
     - **確かめられなかった規則**: ソフトテニスで複数セットを行う形式の、次のセットのサーブ権とコートの側。`UnverifiedRule` で明示的に保留したこと。明治 4cam の試合（9ゲームマッチ）は、この形式を使わないこと。
     - 削除した旧経路
     - 検証の結果（単体テスト、回帰テスト、明治 4cam の69点のバイト一致、規約テスト）
   - 本文に、ローカルの絶対パス・セッション ID・メールアドレスを書きません。
4. PR の番号と完全な HEAD、規約テストを含む検証の結果を報告し、PR の CI の完了を待たずに `state: "done"` を返します。

## 規則
- 共有 `.venv` で `uv sync` を実行しません。
- 規約テストの失敗を、テストの側を緩めて通してはいけません。
