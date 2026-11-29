# #2788 実装指示（#2756 Phase 4: `configuration.py` を用途別 `configuration/` package へ分割）

## 目的
親Issue #2756 の Phase 4（Phase 2a `#2783` と並列先行実施、基準は Phase 1 `#2782` / PR #2791 HEAD `2450ab936cca6813e5047ca20cc5e346f58c1aad`）として、1792行の `src/tennis_scene/configuration.py` を用途別モジュール群 `src/tennis_scene/configuration/` へ分割し、各 CLI・アプリ入口が必要な設定モジュールだけに依存できる状態にする。
`configuration/__init__.py` での全量再 export・互換 shim・転送 wrapper は一切禁止。同一 PR で全 consumer と `src/utils/configuration/inventory.py` を更新し、旧 `src/tennis_scene/configuration.py` を削除する。

## 正確な分割先（`src/tennis_scene/configuration/`）
- `src/tennis_scene/configuration/__init__.py`: 空の docstring のみ（再 export 禁止）。
- `src/tennis_scene/configuration/common.py`: 共通パース・検証プリミティブ（`_mapping`, `_plain`, `_roots`, `_sequence`, `_nullable_sequence`, `_nullable_string_sequence`, `_numeric_pair`, `_positive`, `_unit_interval`, `_non_negative`, `_single_component` 等）。
- `src/tennis_scene/configuration/pipeline.py`: `PipelineRuntimeConfig`, `VideoBatchRuntimeConfig`, `parse_video_batch_config`, `build_ball_detection_config`, `pipeline_asset_configuration`, `_court_side_acquisition`, `_court_side_thresholds`, `_check_court_side_mode_fields`, `validate_pipeline_boundary`, `validate_video_batch_boundary` 等。
- `src/tennis_scene/configuration/clip_studio.py`: `ClipExportRuntimeConfig`, `ClipStudioGUIRuntimeConfig`, `AudioSyncRuntimeConfig`, `ClipStudioRuntimeConfig`, `parse_clip_studio_config`, `validate_clip_studio_boundary` 等。
- `src/tennis_scene/configuration/dataset.py`: `GenerateDatasetRuntimeConfig`, `parse_generate_dataset_config`, `_generate_dataset_runtime`, `validate_generate_dataset_boundary` 等。
- `src/tennis_scene/configuration/visualization.py`: `TennisSceneVisualizationStyleConfig`, `VisualizationRuntimeConfig`, `parse_visualization_config`, `VisualizeTasksRuntimeConfig`, `parse_visualize_tasks_config`, `validate_visualization_boundary`, `validate_visualize_tasks_boundary` 等。
- `src/tennis_scene/configuration/blender.py`: `BlenderExportRuntimeConfig`, `parse_blender_export_config`, `validate_blender_export_boundary`, `BlenderPlacementRuntimeConfig`, `BlenderPlacementRankRuntimeConfig`, `parse_blender_placement_config`, `parse_blender_placement_rank_config`, `validate_blender_placement_boundary`, `blender_placement_mode` 等。
- ※モジュール間の循環 import や、可視化[local path] Studio/Blender 設定が `pipeline` 側へ不要に依存する構造を作らないこと。

## 必須更新対象
1. **全 consumer 更新**: `src/`, `tests/`, `scripts/` にある `src.tennis_scene.configuration` の全 import（52ファイル以上）を用途別の正規モジュール（例: `src.tennis_scene.configuration.pipeline` 等）へ直接更新する。
2. **`src/utils/configuration/inventory.py` 更新**: `validate_clip_studio_boundary`, `validate_blender_export_boundary`, `validate_blender_placement_boundary`, `validate_generate_dataset_boundary`, `validate_video_batch_boundary`, `validate_pipeline_boundary`, `validate_visualization_boundary`, `validate_visualize_tasks_boundary` の参照先を新しい正規モジュールパスへ更新する。
3. **旧ファイル削除と境界検査**:
   - `src/tennis_scene/configuration.py` を同一 PR で削除する。
   - `tests/e2e/development/test_architecture_boundaries.py` に `src.tennis_scene.configuration`（旧単一モジュールとしての直接記号 import / `__init__.py` 再 export 禁止、または適切な検査）を確認・追加する（ただし `src.tennis_scene.configuration` が package として存在する点に注意し、`REMOVED_MODULES` に誤登録して `import src.tennis_scene.configuration` 自体を壊さないこと！代わりに `configuration/__init__.py` が再 export を持たないことと用途別境界を検証するテストを追加する）。
4. **据置対象**:
   - YAML キー名・defaults・override・パス解決・未知キー拒否の仕様は一切変更しない。
   - `src/tennis_scene/pipeline/components/`、`definition.py`、`recipes.py`、`src/tennis_scene/analytics/` の移動は本 PR の対象外（`definition.py` / `orchestrator.py` の `configuration` import 更新のみ行う）。

## スタック・PR 作成ルール
- 本 worktree は先行 PR #2791（`codex/parent-2756-issue-2782-primary`, HEAD `2450ab936cca6813e5047ca20cc5e346f58c1aad`）の上に作成される。
- PR 作成時点で PR #2791 がまだ open の場合は `--base codex/parent-2756-issue-2782-primary` で PR を作成する。すでに PR #2791 が `main` にマージ済みであれば、`git fetch origin main` して境界 commit `2450ab936cca6813e5047ca20cc5e346f58c1aad` より後の自コミットだけを `origin/main` へ載せ替えて `--base main` で PR を作成する。
- PR 本文は日本語で書き、`Closes #2788`、分割表、キャッシュ identity 差分・無効化範囲、実行した全検証結果を明記し、PR CI 完了前に `state: "done"` を返す。

## 必須検証（共有 `.venv` へ `uv sync` 実行禁止！）
- `rg` で旧 `from src.tennis_scene.configuration import` や `src.tennis_scene.configuration.` の非正規参照が 0 件であることを確認（過去 `knowledge/` は書き換えない）。
- `tests/unit/utils/configuration/`（`test_audit.py`, `test_contracts.py`, `test_inventory.py` 含む）全通過。
- `tests/unit/tennis_scene/`（`clip_studio/`, `generate_dataset/`, `pipeline/`, `scripts/`, `visualization/`, `multiview_scene/`, `analytics/`（一時領域展開で実行））・`tests/integration/tennis_scene/`・`tests/e2e/tennis_scene/`・`tests/e2e/development/test_architecture_boundaries.py` の通過。
- `configuration/__init__.py` がシンボルを再 export していないこと、各用途別モジュールが無関係な他用途モジュールへ依存しないことを検証するユニットテストを追加。
- `git check-ignore`・pre-commit（Ruff + mypy）全通過。
