# #2784 実装指示（#2756 Phase 2b: `pipeline/components/people/` 整理と人物骨格三角測量分離・旧 `triangulation.py` 完全削除）

## 目的
親Issue #2756 の Phase 2b として、人物系 component と人物骨格三角測量責務を `src/tennis_scene/pipeline/components/people/` へ集約し、旧 `pipeline/components/triangulation.py` を完全削除する。
互換 re-export・alias・転送 wrapper は一切禁止。同一 PR で全 consumer（`src/`, `tests/`, `scripts/`, 有効な README、テスト内文字列パス参照を含む）を更新して移動元ファイルを削除する。

## 正確な移動・分離対象

### 1. `src/tennis_scene/pipeline/components/people/`（`__init__.py` は空 docstring のみで再 export 禁止）
- `pipeline/components/person_detection.py` → `pipeline/components/people/person_detection.py`
- `pipeline/components/person_features.py` → `pipeline/components/people/person_features.py`
- `pipeline/components/tracking_identity.py` → `pipeline/components/people/tracking_identity.py`
- `pipeline/components/person_tracking.py` → `pipeline/components/people/person_tracking.py`
- `pipeline/components/player_selection.py` → `pipeline/components/people/player_selection.py`
- `pipeline/components/pose_estimation.py` → `pipeline/components/people/pose_estimation.py`
- `pipeline/components/association_appearance.py` → `pipeline/components/people/association_appearance.py`
- `pipeline/components/identity.py` → `pipeline/components/people/identity.py`
- `pipeline/components/people/triangulation.py` を新設し、以下を移設する:
  - 旧 `pipeline/components/triangulation.py` に残っている人物側（`PlayerTriangulationModule`, `PlayerTriangulationOutput`, 専用の `PlayerTriangulationInput`）
  - `pipeline/components/player_reconstruction.py` の人物骨格三角測量責務（`PlayerSkeleton`, `triangulate_players` とその専用ヘルパー）
  - `pipeline/input_assembly/reconstruction.py` の `PlayerTriangulationInputAssembler` を `PlayerTriangulationInput` へ更新する。
- **旧ファイル削除**:
  - 旧8ファイルおよび `pipeline/components/triangulation.py` を同一 PR で完全削除する（計9ファイル削除）。
  - `pipeline/components/player_reconstruction.py` には身体配置 solver 側（`BodyGeometryModel`, `PlacementTrace`, `_PlayerPlacement`, `ReconstructedPlayers`, `trace_player_placement`, `reconstruct_player_bodies`, `placement_weights` 等）だけを残し、`PlayerSkeleton` / `triangulate_players` の再 export は一切置かない（身体配置側は Phase 2c `#2785` で `body/reconstruction.py` へ移設・削除）。

### 2. アーキテクチャ境界検査
- `tests/e2e/development/test_architecture_boundaries.py` の削除済みモジュール一覧へ今回削除した9旧モジュールパス（`person_detection`, `person_features`, `tracking_identity`, `person_tracking`, `player_selection`, `pose_estimation`, `association_appearance`, `identity`, `triangulation`）を追加する。
- 循環 import や `pipeline/runtime/` への逆依存を作らないこと。

### 3. 据置対象
- `body/*`, `events/*`, `scene/*`, `definition.py`, `recipes.py`, `src/tennis_scene/analytics/`（独立維持）。`#2746` Re-ID 本実装や追跡・対応アルゴリズム変更は対象外。

## スタック・PR 作成ルール
- 先行 PR（#2783）がまだ open なら同ブランチを `--base` に指定し、すでに `main` へマージ済みなら `origin/main` へ境界以降を載せ替えて `--base main` で日本語の ready PR（`Closes #2784`）を作成する。
- PR 本文に基準コミットとの `source_digests` 差分と意図したキャッシュ再計算範囲、全検証結果を明記し、PR CI 完了前に `state: "done"` を返す。

## 必須検証（共有 `.venv` へ `uv sync` 禁止！）
- `rg` で今回削除した9旧パスおよび `player_reconstruction` からの `PlayerSkeleton`[local path]`triangulate_players` 参照が残存 0 件であること。
- `tests/unit/tennis_scene/pipeline/`・`tests/unit/tennis_scene/multiview_pose/`・`tests/unit/tennis_scene/multiview_tracking/`・`tests/unit/tennis_scene/multiview_scene/`・`tests/unit/tennis_scene/evaluation/`・`tests/unit/utils/configuration/`・`tests/integration/tennis_scene/`・`tests/e2e/tennis_scene/`・`tests/e2e/development/test_architecture_boundaries.py`・`tests/unit/tennis_scene/analytics/`（一時領域展開）通過。
- `git check-ignore`・pre-commit（Ruff + mypy）全通過。
