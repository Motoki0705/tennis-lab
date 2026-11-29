# #2783 実装指示（#2756 Phase 2a: `pipeline/components/court/`・`pipeline/components/ball/` 整理とボール三角測量分離）

## 目的
親Issue #2756 の Phase 2a（#2782 マージ後の最新 `origin/main` 基準）として、court 系および ball 系の component をそれぞれ `src/tennis_scene/pipeline/components/court/`・`src/tennis_scene/pipeline/components/ball/` へ集約し、`pipeline/components/triangulation.py` からボール三角測量責務を分離する。
互換 re-export・alias・転送 wrapper は一切残さず、同一 PR 内で全 consumer を更新して移動元の旧ファイルを削除する。

## 正確な移動・分離対象

### 1. `src/tennis_scene/pipeline/components/court/`（`__init__.py` は空 docstring のみで再 export 禁止）
- `pipeline/court_assets.py` → `pipeline/components/court/assets.py`
- `pipeline/components/court_kp.py` → `pipeline/components/court/court_kp.py`
- `pipeline/components/camera_geometry.py` → `pipeline/components/court/camera_geometry.py`
- `pipeline/components/court_calibration.py` → `pipeline/components/court/court_calibration.py`
- `pipeline/components/court_side.py` → `pipeline/components/court/court_side.py`
- `pipeline/components/camera_alignment.py` → `pipeline/components/court/camera_alignment.py`

### 2. `src/tennis_scene/pipeline/components/ball/`（`__init__.py` は空 docstring のみで再 export 禁止）
- `pipeline/components/ball_detection.py` → `pipeline/components/ball/ball_detection.py`
- `pipeline/components/ball_evidence.py` → `pipeline/components/ball/ball_evidence.py`
- `pipeline/components/ball_annotations.py` → `pipeline/components/ball/ball_annotations.py`
- `pipeline/components/ball_points.py` → `pipeline/components/ball/ball_points.py`
- `pipeline/components/ball_reconstruction.py` → `pipeline/components/ball/ball_reconstruction.py`
- `pipeline/components/annotation_triangulation.py` → `pipeline/components/ball/annotation_triangulation.py`
- `pipeline/components/triangulation.py` のボール側を `pipeline/components/ball/triangulation.py` へ分離する:
  - `BallTriangulationInput`（`source: ClipSource`, `alignment: CameraAlignmentOutput`, `observations: GroupedObservations`）
  - `BallTriangulationOutput`
  - `BallTriangulationModule`
  - `pipeline/input_assembly/reconstruction.py` の `BallTriangulationInputAssembler` を `BallTriangulationInput` へ更新する。
  - 残る `pipeline/components/triangulation.py` には人物側（`PlayerTriangulationModule`, `PlayerTriangulationOutput`, `TriangulationInput`）だけを残し、ボール側の import や再 export は一切置かない（人物側は Phase 2b `#2784` で `people/triangulation.py` へ移設し旧 `triangulation.py` を完全削除する）。

### 3. アーキテクチャ境界検査・consumer 更新
- 全 consumer（`src/`, `tests/`, `scripts/`, 有効な README、文字列/テスト内ソースパス参照を含む）を新しい正規パスへ更新し、移動元12ファイル（`court_assets.py` および court/ball 旧11ファイル）を削除する。
- `tests/e2e/development/test_architecture_boundaries.py` の削除済みモジュール一覧へ、今回削除した12旧モジュールパスを追加する（`triangulation` は Phase 2b で削除するため今回は追加しない）。
- `pipeline/runtime/` への逆依存や循環 import を作らないこと。

### 4. 据置対象（本 PR では移動しない）
- people・body・events・scene の各 component、`pipeline/definition.py`、`pipeline/recipes.py`、`configuration.py`、`src/tennis_scene/analytics/`（独立維持）。
- ※据置ファイル内にある今回移動した court/ball モジュールへの import は本 PR で新パスへ更新する。

## 必須の検証と制約
1. **キャッシュ identity 記録**:
   - `source_identity.py` の厳格照合と既存互換 manifest JSON 12件の内容は改変しない。
   - PR 本文に基準コミットとの `source_digests` 差分と意図したキャッシュ再計算範囲を明記する（既存キャッシュデータは削除しない）。
2. **意味のあるテスト・回帰確認（共有 `.venv` へ `uv sync` 実行禁止！）**:
   - `rg` で移動元12旧モジュールおよびボール側の旧 `triangulation` 参照が残存 0 件であることを確認する（過去の `knowledge/` 記録は書き換えない）。
   - `BallTriangulationModule` / `BallTriangulationInputAssembler` / `annotation_triangulation` / `court_*` / `camera_*` の契約・保存済み artifact 読込・固定 camera/ball・source pin を検証する。
   - `.venv/bin/python -m pytest` で以下を実行し全通過を確認する:
     - `tests/unit/tennis_scene/pipeline/`
     - `tests/unit/tennis_scene/evaluation/ball3d/`
     - `tests/unit/tennis_scene/multiview_pose/` `tests/unit/tennis_scene/multiview_tracking/` `tests/unit/tennis_scene/multiview_scene/`
     - `tests/unit/tennis_scene/ball_events/`
     - `tests/unit/utils/configuration/`
     - `tests/integration/tennis_scene/`
     - `tests/e2e/tennis_scene/`
     - `tests/e2e/development/test_architecture_boundaries.py`
     - `tests/unit/tennis_scene/analytics/`（共有 `.venv` を触らず一時ディレクトリへ lock 指定依存を展開して実行）
3. **スタック・品質チェック・PR 作成**:
   - 本 worktree は先行 PR #2791（`codex/parent-2756-issue-2782-primary`, HEAD `2450ab936cca6813e5047ca20cc5e346f58c1aad`）の上に作成される。PR 作成時点で PR #2791 がまだ open なら `--base codex/parent-2756-issue-2782-primary` で PR を作成し、すでに `main` へマージ済みであれば `git fetch origin main` して境界 commit より後の自コミットだけを `origin/main` へ載せ替えて `--base main` で PR を作成する。
   - `git check-ignore`、pre-commit（Ruff + mypy）を全変更ファイルで通過させる。
   - 日本語の ready PR を作成し、`Closes #2783`、移動表サマリー、キャッシュ identity 差分・再計算範囲、実行した全検証結果を明記し、PR CI 完了前に `state: "done"` を返す。
