# #2788 親判断: CI が直接 import する `knowledge/runs/` 2行の更新許可と PR 作成指示

親判断として、現行 CI が直接 import して実行する以下2ファイルの `PipelineRuntimeConfig` import 行（計2行のみ、実験記録・数値・レポート本体は不変）を本 PR（#2788）で `src.tennis_scene.configuration.pipeline` へ更新することを許可します（先行 PR #2791 の `23bcb7016` と同一方針）。

- `knowledge/runs/run-meiji-player-model-comparison/baseline_pytorch.py:25`
- `knowledge/runs/run-person-model-speed-baseline/speed_models.py:29`

## 次の作業
1. 上記2行を更新し、該当テスト3件および pre-commit（Ruff・mypy）の通過を確認する。
2. 先行 PR #2791 の最新状態を確認し、open なら `--base codex/parent-2756-issue-2782-primary`、すでに `main` へマージ済みなら `origin/main` へ載せ替えて `--base main` で commit・push・日本語の ready PR（`Closes #2788`）を作成する。
3. PR 本文に分割表、キャッシュ identity 差分、上記2行の CI 整合更新の根拠、全検証結果を明記して、PR CI 完了前に `state: "done"` を返す。
