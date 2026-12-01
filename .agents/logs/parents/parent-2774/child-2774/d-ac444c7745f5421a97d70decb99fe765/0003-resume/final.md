SceneResult v5 を実装し、`multiview-v5` を生成・検証しました。`Closes #2774` を含む ready PR を作成しました。[PR #2786](https://github.com/Motoki0705/tennis-lab/pull/2786)

- Branch `codex/parent-2774-issue-2774-primary`
- HEAD `11eccee4857a6c4e40bbe863d2f9218ed63c03bf`

出力先は `data/tennis_multiview/processed/meiji_4cam/benchmarks/multiview-v5` です。全21,413ファイルのうち21,201件をハードリンク共有し、212件を新規生成しました。再実行は `verified` で終了し、SHA256SUMS の21,412エントリで重複・欠損・不一致は各0件でした。

| 成果物 | SHA-256 |
|---|---|
| `manifest.json` | `7de43b926dd1a06b503bef4499586aa952933151bf8f39eaf727d703e4c6f304` |
| `SHA256SUMS` | `c7da195e265a3d403e3fea3b6e95c48962b4cc3483b6f68093472427e35f9e39` |

全69クリップで v4 の既存 NPY 配列がバイト単位で一致しました。`MeijiBenchmark.load` を通過し、`MeijiBenchmark.scene` と `Annotations.from_scene` も69/69件で確認しました。split は47/11/11、同一性は275 `accepted` と1 `mixed_track` です。`clip_062/p0` は `[0,271)` が `player_04`、`[271,430)` が `player_02` と GT に一致しました。動画サイドカーの参照ハッシュも照合済みです。

pytest は229件通過（新規62件、12.15秒）し、変更した Python 15ファイルの ruff・mypy と pre-commit も通過しました。

```bash
PYTHONPATH=.pytest_cache/meiji-v5-test-deps .venv/bin/python -m pytest -n 0 -q --tb=short --durations=10 \
  tests/unit/tennis_scene/{test_archive.py,test_schema.py,test_scene_result_v5.py,test_meiji_v5_benchmark.py,ball_events/test_meiji_benchmark.py,analytics/test_ingest.py} \
  tests/unit/tasks/ball_refiner_3d/post_training \
  tests/integration/tasks/ball_refiner_3d/test_motion_post_training.py::test_meiji_benchmark_loader_accepts_multiview_v4_manifest
git diff --name-only --diff-filter=AM HEAD^ HEAD -- '*.py' | xargs .venv/bin/python -m ruff check
git diff --name-only --diff-filter=AM HEAD^ HEAD -- '*.py' | xargs .venv/bin/python -m mypy --follow-imports=skip
.venv/bin/python -m pre_commit run --from-ref HEAD^ --to-ref HEAD
```

PR CI は実行中です。正式レビューとマージは親に引き渡します。[CI run #46205599470](https://github.com/Motoki0705/tennis-lab/actions/runs/46205599470)

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}