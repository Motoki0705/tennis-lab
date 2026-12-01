# PR #2791（#2782）正式レビュー Round 1 major 指摘2件の修正指示

正式レビュー（run `parent-2756-2eec971ef278487988a48d8e07ed60c3`, HEAD `cd5c455e1d0a0384babcf533ef2e85b62f45674b`）で以下の major 指摘2件が出ました。両件とも採用し、同一ブランチ（`codex/parent-2756-issue-2782-primary`）で修正・検証・commit・push してください。

## Major 指摘1: 終端ノードの成果物と `SceneResult` の版が食い違っても公開できる
- 箇所: `src/tennis_scene/pipeline/runtime/runner.py:344`, `src/tennis_scene/pipeline/storage/scene_export.py:62`
- 問題: `scene_result` v2 を宣言する `scene_assembly` に有効な v3 の `SceneResult` を読ませると、`finalize_clip` は v2 の成果物参照を付けたまま v3 の公開処理に進んでしまう（旧実装はこの組み合わせを producer 参照の不一致で拒否していた）。
- 対処:
  1. 公開前（`finalize_clip` / `export_scene` 境界）で、終端ノードの宣言・成果物参照（schema/version）と実際の `SceneResult.schema_version` が厳格に一致することを照合し、不一致時は例外で拒否して `scene.json` の公開ポインタや成果物を一切更新しないようにする。
  2. `scene_result` v2 を宣言する終端ノードへ有効な v3 `SceneResult` を読ませた場合（および逆方向の版不一致）に公開が拒否され、`scene.json` の公開ポインタが更新されないことを検証する回帰テストを追加する。

## Major 指摘2: `model_resources` に `model_identities` の互換 re-export が残っている
- 箇所: `src/tennis_scene/pipeline/runtime/model_resources.py:25`
- 問題: `model_identities` の定義元は `src/tennis_scene/pipeline/runtime/inference_runtime.py` であり、`runtime/model_resources.py` に残っていた互換 re-export を `definition.py`、`components/person_features.py`、複数テストが利用しているため、同一関数への入口が二つ残っている。
- 対処:
  1. `model_identities` の全 consumer（`src/`, `tests/`, `scripts/` 全量）を定義元の `src.tennis_scene.pipeline.runtime.inference_runtime` へ統一する。
  2. `src/tennis_scene/pipeline/runtime/model_resources.py` から `model_identities` の互換 re-export を削除する（他にも移動した21モジュール内に同様の旧互換 re-export が残っていないか念のため点検する）。

## 検証・引き渡し条件
1. PR 本文のキャッシュ identity 差分表（`source_digests` 値）が修正後の最新 HEAD と整合するよう更新する。
2. 追加回帰テスト・関連 unit/integration/e2e テスト（`test_architecture_boundaries.py`、`tests/unit/tennis_scene/pipeline/`、`tests/integration/tennis_scene/`、`tests/e2e/tennis_scene/`、`tests/unit/utils/configuration/`、`tests/unit/tennis_scene/analytics/`）および pre-commit（Ruff・mypy）を実行して全通過を確認する（共有 `.venv` へ `uv sync` 禁止）。
3. commit・push し、新 HEAD SHA・各指摘への対処内容・検証結果を報告して、PR CI 完了前に `state: "done"` を返す。
