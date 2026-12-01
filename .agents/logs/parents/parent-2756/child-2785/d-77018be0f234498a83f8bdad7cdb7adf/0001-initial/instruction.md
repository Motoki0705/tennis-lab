# #2785 実装指示（#2756 Phase 2c: `pipeline/components/body/`・`events/`・`scene/` 整理とフラット旧配置の完全解消）

## 目的
親Issue #2756 の Phase 2c として、body 系・events 系・scene 系 component を各領域 subpackage へ移行し、旧 `player_reconstruction.py`・`pipeline/assembly.py`・`pipeline/body_types.py` を整理・削除して、`src/tennis_scene/pipeline/components/` 直下にフラットな `.py`（`__init__.py` を除く）が 0 件の状態を達成する。
互換 re-export・alias・転送 wrapper は一切禁止。

## 正確な移動対象（`__init__.py` は各 subpackage とも空 docstring のみで再 export 禁止）

### 1. `src/tennis_scene/pipeline/components/body/`
- `pipeline/body_types.py` → `pipeline/components/body/types.py`
- `pipeline/components/body_view_selection.py` → `pipeline/components/body/body_view_selection.py`
- `pipeline/components/hmr2_features.py` → `pipeline/components/body/hmr2_features.py`
- `pipeline/components/gvhmr.py` → `pipeline/components/body/gvhmr.py`
- `pipeline/components/fasthmr.py` → `pipeline/components/body/fasthmr.py`
- `pipeline/components/ecpose.py` → `pipeline/components/body/ecpose.py`
- `pipeline/components/player_reconstruction.py`（残る身体配置 solver 全部） → `pipeline/components/body/reconstruction.py`（`motion_alignment/` を利用しコピーしない）
- `pipeline/components/body_placement.py` → `pipeline/components/body/body_placement.py`

### 2. `src/tennis_scene/pipeline/components/events/`
- `pipeline/components/event_detection.py` → `pipeline/components/events/event_detection.py`（`ball_events/` を正本として維持）

### 3. `src/tennis_scene/pipeline/components/scene/`
- `pipeline/assembly.py` → `pipeline/components/scene/assembly.py`
- `pipeline/components/scene_assembly.py` → `pipeline/components/scene/scene_assembly.py`
- `pipeline/components/monocular_plcs.py` → `pipeline/components/scene/monocular_plcs.py`（`test_monocular_plcs.py` 内のソースパス自己参照検査および `test_fasthmr_recipe.py` 等の文字列パス参照も更新すること）

### 4. 旧ファイル削除・アーキテクチャ境界検査
- 上記12旧ファイルを同一 PR で完全削除し、`find src/tennis_scene/pipeline/components -maxdepth 1 -name '*.py'` が `__init__.py` のみになることを確認する。
- `tests/e2e/development/test_architecture_boundaries.py` の削除済みモジュール一覧へ上記12旧モジュールパスを追加する。
- 全 consumer（`src/`, `tests/`, `scripts/`, 有効な README）を更新する。

## スタック・PR 作成ルール
- 先行 PR（#2784）がまだ open なら同ブランチを `--base` に指定し、すでに `main` へマージ済みなら `origin/main` へ境界以降を載せ替えて `--base main` で日本語の ready PR（`Closes #2785`）を作成する。
- PR 本文に基準コミットとの `source_digests` 差分と意図したキャッシュ再計算範囲、全検証結果を明記し、PR CI 完了前に `state: "done"` を返す。

## 必須検証（共有 `.venv` へ `uv sync` 禁止！）
- `rg` で今回削除した12旧パス参照が残存 0 件であること、`pipeline/components/` 直下が `__init__.py` のみであること。
- `tests/unit/tennis_scene/pipeline/`・`tests/unit/tennis_scene/multiview_scene/`・`tests/unit/tennis_scene/ball_events/`・`tests/unit/tennis_scene/visualization/`・`tests/unit/utils/configuration/`・`tests/integration/tennis_scene/`（`test_fasthmr*`, `test_ecpose*`, `test_event_detection*` 等含む）・`tests/e2e/tennis_scene/`・`tests/e2e/development/test_architecture_boundaries.py`・`tests/unit/tennis_scene/analytics/`（一時領域展開）通過。
- `git check-ignore`・pre-commit（Ruff + mypy）全通過。
