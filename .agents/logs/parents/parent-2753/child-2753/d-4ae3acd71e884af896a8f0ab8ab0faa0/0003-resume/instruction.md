# 追加依頼（同じPR #2827 で続ける）: CI失敗の修正と main の取り込み（規則は固定のまま）

PR #2827（HEAD `b91e832`）のCIが2件失敗している。終了原因GTの人間確認を待つ間に、次を行ってほしい。**推定規則（規則版 v2）の判定ロジック・閾値は変えない。** test split と終了原因GTは引き続き使わない。

1. **CI失敗の修正**: 新しいCLI入口 `src.tennis_scene.analytics.point_outcome.__main__:main` が、パス境界の台帳に登録されていない。
   - `tests/unit/utils/configuration/test_contracts.py::test_all_inventoried_runtime_boundaries_expose_truthful_authorities`（左集合に余分: `src.tennis_scene.analytics.point_outcome.__main__:main`）
   - `tests/unit/utils/configuration/test_audit.py::test_repository_source_satisfies_current_audit`（`BoundaryAuditIssue(boundary_id='src.tennis_scene.analytics.point_outcome.__m…', … NonHydraPathBoundary.validate …)`）
   既存の `src.tennis_scene.analytics.ingest` の境界がどう台帳・契約・監査に登録されているかに倣い、正規の手順で登録する。テストの期待値を緩めたり、監査を除外したりして通すことはしない。原因と直した場所を報告する。
2. **main の取り込み**: #2756（Tennis Scene 構造整理）の Phase 1〜4 が main にマージ済みで、旧ファイルの削除と import の移動があった（互換 re-export なし）。主な移動先: `src.tennis_scene.configuration` → `configuration.<用途>`、`pipeline/definition.py`・`pipeline/recipes.py` → `pipeline/recipes/{registry,assets,standard}.py`、`components/event_detection.py` → `components/events/event_detection.py`、人物系 → `components/people/`、身体系 → `components/body/`。origin/main をこのブランチへ merge し、#2827 が追加・変更したファイルの参照を新しい場所へ合わせる。
   - 未マージの PR #2888（#2756 Phase 5）は `clip_studio/__init__.py` から export 系の再 export を外す予定。#2827 のコードが `src.tennis_scene.clip_studio` から export 系を import しているなら、`from src.tennis_scene.clip_studio.export import ...` に直しておく。
   - Alembic revision が main 側で増えていたら、`0003_point_predictions` の down_revision と連番を確認し、head が1本になるようにする。
3. **規則が変わっていないことの確認**: 取り込みと修正の前後で、train/val の開発評価（`outputs/point-outcome/development-v2.json` と `development.csv` を作った同じコマンド、oracle_v4 と auto_events の両方）を再実行し、各点の判定・保留理由・指標が完全に一致することを確かめる。auto_events の入力ハッシュも一致を確かめる。差が出たら直さずに理由を報告する。
4. pre-commit と関連テスト（`tests/unit/utils/configuration`、`tests/unit/tennis_scene/analytics`、PostgreSQL 統合テスト）を通して同じPRへ push する。PR本文の参照は `Refs #2753` のままにする（closing keyword は親が最終評価後に付ける）。

最終メッセージには、CI失敗の原因と修正、main 取り込みで直した参照、規則不変の確認結果（前後一致の対象と方法）、新しいHEADを書き、PR CI完了前に `PARENT_RESULT {"schema_version":1,"state":"done","wait":null}` で終える。
