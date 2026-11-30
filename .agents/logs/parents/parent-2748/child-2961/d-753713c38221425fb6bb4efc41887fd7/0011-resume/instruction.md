# #2961 続きの指示（実装の PR を作る）

段階 A2 の切り分けを受け取りました。主因はボール3Dの被覆、という結論を採用します。

## 親が行った Issue の変更
- 全長の実行と評価の受入条件を、新しい子 #2992（C7）へ移しました。
  - #2992 では、検出器と Refiner の重みを固定したまま、ボール3Dの被覆を上げる設定を train/val で選びます。判定が回復したら、#2992 の中で全長を実行します。
- #2961 は、窓の経路の実装と、段階 A・A2 の記録までで完了とします。
  - 受入条件は、残りの3項目です。
    - 窓の被覆と割合
    - 2段目の自動化と試験区間の評価
    - テスト・CI・README
  - タイトルの「全長の実行と評価」を「試験区間の評価」に改めました。
- 段階 B（全長）は、この Issue では行いません。

## やること
1. `git fetch origin` し、`origin/main` を実装の branch に取り込みます。
2. **main の CI の失敗**
   - main は現在、次のテストで CI が失敗しています。
     - `tests/e2e/development/test_architecture_boundaries.py::test_tennis_scene_does_not_reexport_imported_symbols`
   - 原因は、マージ済みの PR #2874（別の親の作業）です。`src/tennis_scene/evaluation/body_placement/stages.py` が `TorsoDirection`・`face_signed_heading`・`torso_direction` を `X as X` で再公開しています。
   - 取り込んだ時点で、まだ失敗する場合は、最小の修正を別のコミットにします。
     - `stages.py` では、使う名前だけを通常の import にします。
     - テスト（`tests/unit/tennis_scene/evaluation/body_placement/test_stages.py` など）は、`heading` から直接 import します。
     - PR 本文に「main の CI 失敗の修正を含む」と書きます。
   - main で直っていれば、何もしません。
3. 次をすべて通します。
   - 単体テスト
   - PostgreSQL の結合テスト（`CI_REQUIRE_POSTGRES=1`）
   - パイプラインの結合と境界の検査（`test_architecture_boundaries.py`）
   - `db check`
   - 変更した Python の pre-commit
4. **ready の PR を作ります**（`--base main`、本文は日本語、`Closes #2961`）。本文には次を含めます。
   - 変更の要約（1段目の CLI、窓の切り出し、2段目の自動化、窓リリースの analytics への受け入れ、observed 境界の必須化）
   - 試験区間の主要な数値と、段階 A2 の結論（記録 branch のノードへのリンク）
   - 全長の実行は #2992 に移したこと
   - 互換 manifest（`pipeline/provenance/*_cache_compatibility.json`）は変えていないこと
   - 全 src の識別子が変わり、キャッシュが次回に再計算されること
   - テストと CI の結果
   - PR 本文に、ローカルの絶対パス・セッション ID・個人のメールアドレスを書かない
5. 記録の PR はまだ作りません。実装の PR のマージ後に、親が指示します。
6. CI の結果を待たずに報告して構いません。待つ場合は、parent-session の CI 待機の手順に従います。

## 最終報告
- PR 番号と HEAD
- 取り込んだ main の SHA
- main の CI 失敗の修正を含めたかどうか
- テストの件数と時間
- CI の状態
