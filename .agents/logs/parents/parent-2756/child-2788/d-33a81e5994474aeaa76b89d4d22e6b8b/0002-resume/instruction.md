# #2788 再確認＋PR作成指示

ローカル回帰ジョブ `20261129T020617Z_2dea439ccc0c_issue-2788-scene-regression` の結果:
- **2,504 passed** + frozen V4 69クリップ・829ファイル・時刻差0.0s照合通過！
- 唯一の失敗は並列実行時の FD 上限エラー（`OSError: [Errno 24] Too many open files`）:
  `tests/integration/tennis_scene/test_shared_clip_execution.py::test_clip_appearance_conditions_invalidate_cached_association_and_marker[capture_property]`
- また、親側で worktree のベースを先行 PR #2791 の最新 HEAD `23bcb7016565665cc0c302ce58a16ecf313bdad1` へ fast-forward 済みです（ステージ済み差分はそのまま保持）。

## 対処内容
1. `tests/integration/tennis_scene/test_shared_clip_execution.py` を単独（`-n 0` または少数ワーカー）で再実行して全通過を確認する。
2. 念のため `.agents/memory/` や `tests/unit/utils/configuration/`、`tests/e2e/development/test_architecture_boundaries.py`、pre-commit（Ruff・mypy）が最新ツリーで通ることを確認する。
3. 先行 PR #2791 の最新状態を確認し、open なら `--base codex/parent-2756-issue-2782-primary`、すでに `main` へマージ済みなら `origin/main` へ載せ替えて `--base main` で commit・push・日本語の ready PR（`Closes #2788`）を作成する。
4. PR 本文に分割表、キャッシュ identity 差分（最終コミット値）、全検証結果を明記し、PR CI 完了前に `state: "done"` を返す。
