# #2783 回帰テスト1件修正＋PR作成指示

ローカル回帰ジョブ `20261129T020203Z_7bd8345c90d3_issue-2783-scene-regression` の結果:
- **1,696 passed, 1 error**（残り全テスト通過）
- 唯一のエラー:
  `tests/integration/tennis_scene/test_cross_source_batching.py`:
  `ImportError: cannot import name 'ball_detection' from 'src.tennis_scene.pipeline.components'`

## 対処内容
1. `tests/integration/tennis_scene/test_cross_source_batching.py` の `from src.tennis_scene.pipeline.components import ...` を新しい正規パス（`src.tennis_scene.pipeline.components.ball` / `court`）へ修正する。あわせて `rg "from src\.tennis_scene\.pipeline\.components import"` でリポジトリ全体（`src/`, `tests/`, `scripts/`）に同様の旧形式 import が残っていないか確認する。
2. 先行 PR #2791（`codex/parent-2756-issue-2782-primary`）の最新 HEAD が `23bcb7016565665cc0c302ce58a16ecf313bdad1` に進んでいる（CI 消費者修正1コミット）。`git fetch origin codex/parent-2756-issue-2782-primary main` し、PR #2791 がまだ open なら `23bcb7016565665cc0c302ce58a16ecf313bdad1` を取り込んで（または載せ替えて）`--base codex/parent-2756-issue-2782-primary` で PR を作成する。すでに `main` へマージ済みであれば `origin/main` へ載せ替えて `--base main` で作成する。
3. 修正後に `tests/integration/tennis_scene/test_cross_source_batching.py`・`tests/e2e/development/test_architecture_boundaries.py`・関連テストおよび pre-commit（Ruff・mypy）を実行して通過を確認する。
4. キャッシュ identity 差分表を最終コミット基準で確定し、commit・push・日本語の ready PR（`Closes #2783`）を作成して、PR CI 完了前に `state: "done"` を返す。
