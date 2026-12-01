# #2782 実装指示（#2756 Phase 1: `pipeline/runtime/`・`pipeline/provenance/`・`pipeline/orchestration/` 分離と `runner` 逆依存除去）

## 目的
親Issue #2756 の Phase 1 として、`src/tennis_scene/pipeline/` 直下に同居している実行基盤・provenance・オーケストレーションの責務を3つの subpackage へ分離し、`runner.py` から具体 component（`event_detection`）への逆依存を完全に除去する。
互換 re-export・alias・転送 wrapper・`__getattr__` shim は一切残さず、同一 PR 内で全 consumer を更新して旧ファイルを削除する。

## 正確な移動対象（Phase 0 確定移動表）

### 1. `src/tennis_scene/pipeline/runtime/`
以下を移動し、旧ファイルを削除する（`__init__.py` は空 docstring のみで再 export しない）:
- `pipeline/execution_plan.py` → `pipeline/runtime/execution_plan.py`
- `pipeline/runner.py` → `pipeline/runtime/runner.py`
- `pipeline/batching.py` → `pipeline/runtime/batching.py`
- `pipeline/inference_runtime.py` → `pipeline/runtime/inference_runtime.py`
- `pipeline/errors.py` → `pipeline/runtime/errors.py`
- `pipeline/model_assets.py` → `pipeline/runtime/model_assets.py`
- `pipeline/model_resources.py` → `pipeline/runtime/model_resources.py`
- `pipeline/tensorrt_assets.py` → `pipeline/runtime/tensorrt_assets.py`

**必須の責務修正（`runner.py` の逆依存除去）**:
- 現行 `runner.py:21` は `from src.tennis_scene.pipeline.components.event_detection import EVENT_DETECTION` を持ち、`finalize_clip()` 内で `key = (clip_id, EVENT_DETECTION)` / `"scene_assembly"` をハードコードしている。
- これを完全に廃止し、`ClipExecution` / `ExecutionPlan` の明示的な契約（例: `scene_node` フィールド、または `ExecutionPlan` 構築側が明示宣言した終端 `SceneResult` ノード名）で `finalize_clip()` が終端ノードを解決するようにする。静かなフォールバックは禁止し、終端ノードが存在しない[local path]`SceneResult` でない場合は明示エラーとする。
- `src/tennis_scene/pipeline/runtime/` 配下の全ファイルで `src.tennis_scene.pipeline.components`・`src.tennis_scene.clip_studio`・`src.tennis_scene.scripts` 等への import が 0 件であることをユニットテストでも検証する。

### 2. `src/tennis_scene/pipeline/provenance/`
以下を一組で移動し、旧ファイルを削除する（`__init__.py` は空 docstring のみで再 export しない）:
- `pipeline/source_identity.py` → `pipeline/provenance/source_identity.py`
- 全11件の `pipeline/*_cache_compatibility.json` → `pipeline/provenance/*_cache_compatibility.json`（JSON の内容自体は履歴契約のためバイト単位で一切改変しないこと）
- `pipeline/artifacts.py` → `pipeline/provenance/artifacts.py`
- `pipeline/appearance_media.py` → `pipeline/provenance/appearance_media.py`
- `pipeline/video_artifact.py` → `pipeline/provenance/video_artifact.py`

**パッケージデータ・キャッシュ互換の必須確認**:
- `pyproject.toml` の `[tool.setuptools.package-data]` にある `"src.tennis_scene.pipeline"` を `"src.tennis_scene.pipeline.provenance"` へ更新し、全11件の `*_cache_compatibility.json` を漏れなく明示登録する。
- `source_identity.py` の厳格照合（全 `after` ハッシュ完全一致のみ正規化）は緩めない。広いパス除外や特例は追加しない。
- `tests/integration/tennis_scene/test_fp32_cache_compatibility.py` や `test_event_detection_cache.py` 等の既存互換テストが `source_identity` の新パスから実行され全件通過すること（履歴テスト用の辞書キー `"tennis_scene/pipeline/source_identity.py"` 等は manifest の履歴内容と整合する形で維持し、live `source_digests` 側の比較ロジックに不整合が出ないか丁寧に検証する）。
- PR 本文に「キャッシュ identity 差分と意図した無効化範囲」（どのパスが移動・変更され、既存キャッシュデータは削除せず新規実行時の `source_digests` が意図的に更新されること、保存済み `SceneResult`[local path] artifact・frozen V4 の読込互換は維持されること）を明記する。

### 3. `src/tennis_scene/pipeline/orchestration/`
以下を移動し、旧ファイルを削除する（`__init__.py` は空 docstring のみで再 export しない）:
- `pipeline/orchestrator.py` → `pipeline/orchestration/orchestrator.py`
- `pipeline/video_batch.py` → `pipeline/orchestration/video_batch.py`
- `pipeline/dataset_publication.py` → `pipeline/orchestration/dataset_publication.py`
- `pipeline/clip_inputs.py` → `pipeline/orchestration/clip_inputs.py`
- `pipeline/source.py` → `pipeline/orchestration/source.py`
- `pipeline/feature_flags.py` → `pipeline/orchestration/feature_flags.py`
- `pipeline/body_artifacts.py` → `pipeline/orchestration/body_artifacts.py`
- `pipeline/ecpose_artifacts.py` → `pipeline/orchestration/ecpose_artifacts.py`
- `pipeline/people_artifacts.py` → `pipeline/orchestration/people_artifacts.py`

### 4. `src/tennis_scene/pipeline/__init__.py` の旧転送削除
- 現行 `pipeline/__init__.py` にある `TennisSceneOrchestrator` の `__getattr__` 転送を削除し、空のパッケージ docstring のみにする。
- `from src.tennis_scene.pipeline import TennisSceneOrchestrator` を使っている全 consumer（`src/tennis_scene/scripts/run_pipeline.py`, `src/tennis_scene/scripts/generate_dataset.py`, `tests/` 全件）を `from src.tennis_scene.pipeline.orchestration.orchestrator import TennisSceneOrchestrator` へ直接更新する。

### 5. 据置対象（本PRでは移動しない）
- `pipeline/contracts.py`, `pipeline/observation_types.py`, `pipeline/body_types.py`, `pipeline/frame_sampling.py`, `pipeline/court_assets.py`, `pipeline/assembly.py`, `pipeline/definition.py`, `pipeline/recipes.py`
- `pipeline/components/`, `pipeline/input_assembly/`, `pipeline/storage/`, `pipeline/imports/`, `pipeline/direct_annotation/`, `pipeline/video_court/`, `pipeline/video_court_side/`
- `src/tennis_scene/analytics/`（独立維持、移動禁止）
- ※据置ファイル内にある移動済みモジュールへの import は本 PR で新パスへ更新する。

## 必須の検証と制約
1. **全 consumer 網羅確認**: `src/`, `tests/`, `scripts/`, `pyproject.toml`, `src/utils/configuration/inventory.py` に対し `rg` で移動した全旧モジュールパス・旧 `from src.tennis_scene.pipeline import ...` が残存 0 件であることを確認する（過去の `knowledge/` 記録は書き換えない）。
2. **意味のあるテスト追加**:
   - `pipeline/runtime/` 配下に `pipeline.components` への import が存在しないこと、`finalize_clip` が宣言済み終端ノード（`event_detection` 有効時・`scene_assembly` のみ時・未登録/非 `SceneResult` エラー時）で正しく動作することを検証するユニットテストを追加する。
3. **テスト実行（共有 `.venv` へ `uv sync` 実行禁止！）**:
   - `.venv/bin/python -m pytest` で以下を実行し全通過を確認する:
     - `tests/unit/tennis_scene/pipeline/`
     - `tests/unit/tennis_scene/scripts/`
     - `tests/unit/tennis_scene/generate_dataset/`
     - `tests/unit/tennis_scene/multiview_pose/` `tests/unit/tennis_scene/multiview_tracking/` `tests/unit/tennis_scene/multiview_scene/`
     - `tests/unit/tennis_scene/ball_events/`
     - `tests/unit/utils/configuration/`
     - `tests/integration/tennis_scene/`
     - `tests/integration/tasks/annotation/test_scene_workflow.py`
     - `tests/e2e/tennis_scene/`
     - `tests/e2e/tasks/annotation/test_workflow.py`
     - `tests/e2e/development/test_architecture_boundaries.py`
   - `tests/unit/tennis_scene/analytics/` も、共有 `.venv` を変更せずに必要パッケージ（`sqlalchemy` 等）が無い場合は一時ディレクトリへ lock 指定版を展開して `PYTHONPATH` で実行し通過を確認する（`uv sync` は絶対禁止）。
4. **品質チェック**:
   - `git check-ignore` で新規ファイルが無視されないことを確認する。
   - pre-commit（Ruff + mypy）を全変更ファイルで通過させる。
5. **PR 作成**:
   - PR 本文は日本語で書き、`Closes #2782`、移動表サマリー、`runner.py` 逆依存除去の設計、キャッシュ identity 差分・無効化範囲、実行した全検証結果を明記する。
