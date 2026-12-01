# PR #2798（#2788）正式レビュー Round 1 major 指摘2件の修正指示

正式レビュー（run `parent-2756-83bd38fd0caf47cabfa51991a2ed5459`, HEAD `82c08ec634aefa04f1ff39db5fc4211dacb7daca`）で以下の major 指摘2件が出ました。両件とも採用し、同一ブランチ（`codex/parent-2756-issue-2788-primary`）で修正・検証・commit・push してください。

## Major 指摘1: 保存済みバッチの設定読込が標準再構成の設定一式を読み込む[local path]`pipeline.py` の可視化依存
- 箇所:
  - `src/tennis_scene/multiview_scene/configuration.py:14`
  - `src/tennis_scene/configuration/pipeline.py:23`
- 問題:
  1. `multiview_scene/configuration.py` が共有配置スキーマ1件を使うために `configuration.pipeline` を import しており、FastHMR・ECPose・ボール検出・dataset の設定まで読み込んでしまう。
  2. `configuration/pipeline.py` が画像寸法の `parse_hw` を使うために、`matplotlib.pyplot` を読み込む可視化オーケストレーターへ依存している。
- 対処:
  1. 共有する配置スキーマと画像寸法パーサー（`parse_hw` 等）を利用側が直接 import できる軽量な定義元（例: `configuration/common.py` または専用の軽量共通モジュール）へ移設し、現在の型・検証・拒否条件を完全維持する（再 export や shim は置かない）。
  2. `multiview_scene/configuration.py` が `configuration.pipeline` を import しないこと、および `configuration/pipeline.py` が可視化モジュール[local path]`matplotlib.pyplot` を読み込まないことを冷起動または AST/import テストで検証する。

## Major 指摘2: 境界テストが別用途の設定モジュールを経由する import を検出できない
- 箇所:
  - `tests/e2e/development/test_architecture_boundaries.py:1961`
  - `tests/unit/tennis_scene/configuration/test_boundaries.py:21`
- 問題:
  - `rays_configuration.py` が `PATHS_SCHEMA` を定義元 `configuration.common` ではなく `configuration.pipeline` 経由で import する差し替えを行っても、`pipeline` 内に同名シンボルがあるため既存の静的 import 検査と consumer 境界検査を両方通過してしまう。
- 対処:
  1. `test_architecture_boundaries.py`（および必要に応じ `test_boundaries.py`）の既存 AST 走査を拡張し、`src.tennis_scene.configuration.<module>` から import される各シンボルが、そのモジュール自身で定義（所有）されていることを照合する（他用途モジュールからの間接 import・再参照を拒否する）。
  2. `rays_configuration.py` 等で `PATHS_SCHEMA` を `configuration.pipeline` 経由へ差し替えた場合に、確実に拒否されることを検証する故障注入テストケースを追加する。

## 検証・引き渡し条件
1. 先行 PR #2791 の最新状態を確認する（open ならそのまま `--base codex/parent-2756-issue-2782-primary`、すでに `main` にマージ済みであれば `origin/main` へ載せ替えて `--base main` へ切替）。
2. PR 本文のキャッシュ identity 差分表・検証結果を新 HEAD 基準で更新する。
3. 追加テスト・`tests/unit/tennis_scene/configuration/`・`tests/unit/utils/configuration/`・`tests/e2e/development/test_architecture_boundaries.py`・`tests/unit/tennis_scene/multiview_scene/`・関連テスト・pre-commit（Ruff・mypy）を通過させて commit・push し、PR CI 完了前に `state: "done"` を返す（共有 `.venv` へ `uv sync` 禁止）。
