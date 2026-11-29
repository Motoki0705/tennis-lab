# #2787 実装指示（#2756 Phase 3: `pipeline/recipes/` 分離と `definition.py`・`recipes.py` のレシピ構築責務整理）

## 目的
親Issue #2756 の Phase 3 として、`src/tennis_scene/pipeline/recipes.py`（28行）と `src/tennis_scene/pipeline/definition.py`（672行）に集中している recipe 名検証・モデル資産束縛・DAG 組立責務を `src/tennis_scene/pipeline/recipes/` パッケージへ分離し、`standard` の共通土台を再利用しつつ `fasthmr` / `ecpose` の差分を明示する。
互換 re-export・alias・転送 wrapper は一切禁止（#2756 合意 A3）。同一 PR で全 consumer（`src/`・`tests/`・`configs/`・CLI・README・CI から直接 import される `knowledge/runs/` の該当行）を更新し、旧 `pipeline/recipes.py`・`pipeline/definition.py` を削除する。過去の実験記録の本文は書き換えない。

## 基準と積み方（スタック）
- この worktree は PR #2816（#2785 Phase 2c、branch `codex/parent-2756-issue-2785-v2`、HEAD `4c1601a5a44217453d9bf8f96b3d48323a81a83a`）の上に作成済み。#2816 は PR #2803（#2784 Phase 2b）の上に積まれている。両 PR とも正式レビュー approve 済みで、親がこれから順に main へ載せ替えてマージする。
- PR #2798（#2788 Phase 4: `configuration.py` → `configuration/` パッケージ分割）も main へのマージ直前。`definition.py` への影響は import 1 行程度。
- **PR を作成する直前に必ず `git fetch origin` し、次のとおり基準を決める**:
  - #2816 が main へマージ済み → 自分の commit だけを `origin/main` へ載せ替え（`git rebase --onto origin/main <#2816 の HEAD> HEAD` の要領）、`--base main` で PR を作る。
  - #2816 が未マージ → その時点の `origin/codex/parent-2756-issue-2785-v2` へ載せ替え、`--base codex/parent-2756-issue-2785-v2` で PR を作る。
  - 載せ替えで #2798 由来の競合が出たら、新しい `src.tennis_scene.configuration.<用途>` の定義元 import に合わせて解消する（shim 禁止）。
- PR は日本語・ready で作成し、本文に `Closes #2787` を書く。

## 分離先（`src/tennis_scene/pipeline/recipes/`、`__init__.py` は docstring のみで再 export 禁止）
- `recipes/registry.py`: `recipes.py` の recipe 名検証・`parse_recipe`・`recipe_directory`・`RecipeName` 等、recipe 名と出力パス解決。
- `recipes/assets.py`: モデル選択・資産束縛・`standard_model_components`・`declared_model_identities`・`publication_model_identities`・`enabled_model_assets`・`person_detection_settings`・`person_pose_feature_settings`・人物 runtime identity 等。
- `recipes/standard.py`: `standard_definition`・共通 DAG / node 組立・`fasthmr` / `ecpose` の明示的な差分構築・`check_shared_side_execution`・`validate_override_names`・`component_override_identity`・`binds_appearance_media` 等。
- 上記は Phase 0 移動表に基づく目安。実コードを読んで責務の境界がより明確になる配置があれば採用してよいが、理由を PR 本文に書く。新しいファイル名は機能が伝わる名前にし、Issue 番号を名前に入れない。

## 必須要件
1. node 名、依存 edge、InputPort、schema / version、optional 機能無効化、execute / load、`ClipExecution.scene_node`、publication model identities の意味を移行前と完全一致させる。
2. `pipeline/runtime/` へモデル選択・recipe 依存を逆流させない（`tests/e2e/development/test_architecture_boundaries.py` の既存規則を満たし、必要なら recipes → runtime の一方向を検査する規則を追加）。
3. 旧 `pipeline/recipes.py`・`pipeline/definition.py` を削除し、`test_architecture_boundaries.py` の削除済みモジュール一覧へ追加する。dynamic target（Hydra `_target_`、文字列 import、CLI 入口）も含め旧パス参照を 0 件にする。
4. `standard`・`fasthmr`・`ecpose`・`monocular_plcs`（および multiview_scene が使う recipe 経路）について、DAG ノード集合・依存 edge・InputPort・optional 機能無効化・`ClipExecution.scene_node` を移行前の値と照合する回帰テストを整備する。移行前の値は基準 commit のコードから取得して固定し、テストがその固定値と比べる形にする（移行後のコード自身から期待値を作らない）。
5. キャッシュ identity: `source_identity.py` の厳格照合を維持する。基準 commit と新 HEAD の `source_digests` 差分を取り、単純移動で同等確認できる範囲だけ互換 manifest で正規化し、ファイル分割を伴う箇所は明示的にキャッシュ無効化する。全 12 個の `*_cache_compatibility.json` は byte-identical を維持する。PR 本文にキャッシュ digest 差分・再利用根拠・意図した無効化（再計算）範囲を明記する。既存キャッシュは削除しない。
6. frozen V4（`meiji_4cam/benchmarks/multiview-v4/`）・`projects.json`・保存済み `SceneResult` / component artifact の読込契約を維持する。

## 対象外
`configuration.py` の分割（Phase 4 / #2788）、`multiview_pose → multiview_tracking → multiview_scene` を recipe 列挙へ統合する機能変更、既定モデル・アルゴリズム・閾値の変更、`src/tennis_scene/analytics/` の移動（参照更新のみ可）。

## 必須検証（共有 `.venv` で `uv sync` 禁止。GPU パッケージが消える）
- `rg` で旧 `pipeline.recipes`（モジュール単体の import）・`pipeline.definition` 参照が有効なコード・設定・README に 0 件。
- `tests/unit/tennis_scene/pipeline/`・`tests/unit/tennis_scene/scripts/`・`tests/unit/tennis_scene/multiview_scene/`・`tests/unit/utils/configuration/`・`tests/integration/tennis_scene/`・`tests/e2e/tennis_scene/`・`tests/e2e/development/test_architecture_boundaries.py` が通過。1分以上かかる pytest は共通指示どおり `parent.local_jobs` で起動して待機を宣言する。
- `tests/unit/tennis_scene/analytics/` と PostgreSQL 結合テスト: `uv.lock` 固定版の `sqlalchemy`・`psycopg`・`alembic` を worktree 内の git 管理外ディレクトリ（例 `outputs/analytics-test-deps/`、`git check-ignore` で確認）へ `uv pip install --target` などで展開し、`PYTHONPATH` で渡して実行する。共有 `.venv` へは入れない。
- 新規ファイルの `git check-ignore` 確認、pre-commit（Ruff + mypy）通過。

## 完了時の報告
ready PR の番号・完全な HEAD・base・検証結果（件数・所要時間）・キャッシュ identity 差分の要約・未確認事項を報告し、PR CI 完了前に `state: "done"` を返す。
