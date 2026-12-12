## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261212T172734Z_616a983f4e2f_i4501-merge-cpu",
      "name": "i4501-merge-cpu",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 44.111,
      "log": "[local path]",
      "log_excerpt": "Loading `train_dataloader` to estimate number of stepping batches.\n/home/kamimura/projects/tennis-lab/.claude/worktrees/codex-verify-4546-20196daa4/.venv/lib/python3.11/site-packages/pytorch_lightning/utilities/_pytree.py:21: `isinstance(treespec, LeafSpec)` is deprecated, use `isinstance(treespec, TreeSpec) and treespec.is_leaf()` instead.\n/home/kamimura/projects/tennis-lab/.claude/worktrees/codex-verify-4546-20196daa4/.venv/lib/python3.11/site-packages/pytorch_lightning/trainer/connectors/data_connector.py:434: The 'train_dataloader' does not have many workers which may be a bottleneck. Consider increasing the value of the `num_workers` argument` to `num_workers=11` in the `DataLoader` to improve performance.\n/home/kamimura/projects/tennis-lab/.claude/worktrees/codex-verify-4546-20196daa4/.venv/lib/python3.11/site-packages/pytorch_lightning/loops/fit_loop.py:321: The number of training batches (1) is smaller than the logging interval Trainer(log_every_n_steps=50). Set a lower value for log_every_n_steps if you want to see logs for the training epoch.\n/home/kamimura/projects/tennis-lab/.claude/worktrees/codex-verify-4546-20196daa4/.venv/lib/python3.11/site-packages/pytorch_lightning/trainer/connectors/data_connector.py:434: The 'val_dataloader' does not have many workers which may be a bottleneck. Consider increasing the value of the `num_workers` argument` to `num_workers=11` in the `DataLoader` to improve performance.\n/home/kamimura/projects/tennis-lab/.claude/worktrees/codex-verify-4546-20196daa4/.venv/lib/python3.11/site-packages/pytorch_lightning/trainer/connectors/data_connector.py:378: You have overridden `transfer_batch_to_device` in `LightningModule` but have passed in a `LightningDataModule`. It will use the implementation from `LightningModule` instance.\n/home/kamimura/projects/tennis-lab/.claude/worktrees/codex-verify-4546-20196daa4/.venv/lib/python3.11/site-packages/pytorch_lightning/utilities/data.py:79: Trying to infer the `batch_size` from an ambiguous collection. The batch size we found is 1. To avoid any miscalculations, use `self.log(..., batch_size=batch_size)`.\n`Trainer.fit` stopped: `max_epochs=1` reached.\n[ball_detection] train windows: {\"tracknet\": {\"clips\": 1, \"clips_shorter_than_window\": 0, \"frames\": 8, \"supervised_frames\": 8, \"windows\": 1, \"windows_without_supervision\": 0}}\n[ball_detection] val windows: {\"tracknet\": {\"clips\": 1, \"clips_shorter_than_window\": 0, \"frames\": 8, \"supervised_frames\": 8, \"windows\": 1, \"windows_without_supervision\": 0}}\nTraining complete. Outputs saved to [local path] steps=1 seconds=9.64"
    },
    {
      "job_id": "20261212T172734Z_ef003aecf96b_i4501-merge-ci-compare",
      "name": "i4501-merge-ci-compare",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 1230.461,
      "log": "[local path]",
      "log_excerpt": "main 214 {'ERROR': 34, 'FAILED': 180}\ncess'), ('CPU lane plan', 'success'), ('System dependency tests', 'failure'), ('CPU tests (2)', 'failure'), ('CPU tests (1)', 'failure'), ('CPU tests (6)', 'failure'), ('CPU tests (3)', 'failure'), ('CPU tests (7)', 'failure'), ('CPU tests (9)', 'failure'), ('CPU tests (5)', 'failure'), ('CPU tests (4)', 'failure'), ('CPU tests (8)', 'failure'), ('CPU tests (0)', 'failure'), ('Python', 'failure')]\nTest jobs 12 failed with no pytest entries []\nsummary_changed 1 ['FAILED tests/e2e/tennis_scene/test_publication_failures.py::test_publication_failure_exits_nonzero_and_keeps_failure_record[single]']\npr 214 {'ERROR': 34, 'FAILED': 180}\nlure'), ('CPU lane plan', 'success'), ('System dependency tests', 'failure'), ('CPU tests (3)', 'failure'), ('CPU tests (0)', 'failure'), ('CPU tests (2)', 'failure'), ('CPU tests (7)', 'failure'), ('CPU tests (6)', 'failure'), ('CPU tests (4)', 'failure'), ('CPU tests (5)', 'failure'), ('CPU tests (1)', 'failure'), ('CPU tests (8)', 'failure'), ('CPU tests (9)', 'failure'), ('Python', 'failure')]\nTest jobs 12 failed with no pytest entries []\nmain 217 {'ERROR': 34, 'FAILED': 183}\nlure'), ('CPU lane plan', 'success'), ('System dependency tests', 'failure'), ('CPU tests (7)', 'failure'), ('CPU tests (0)', 'failure'), ('CPU tests (6)', 'failure'), ('CPU tests (9)', 'failure'), ('CPU tests (4)', 'failure'), ('CPU tests (5)', 'failure'), ('CPU tests (2)', 'failure'), ('CPU tests (1)', 'failure'), ('CPU tests (3)', 'failure'), ('CPU tests (8)', 'failure'), ('Python', 'failure')]\nTest jobs 12 failed with no pytest entries []\n3 ['FAILED tests/e2e/tennis_scene/test_video_court_cli.py::test_single_clip_cli_loads_pinned_shared_geometry_or_records_failure[False]', 'FAILED tests/e2e/tennis_scene/test_video_court_cli.py::test_single_clip_cli_loads_pinned_shared_geometry_or_records_failure[True]', 'FAILED tests/unit/tennis_scene/test_person_model_assets.py::test_pipeline_and_visualization_share_body_model_and_smpl_regressor']\nsummary_changed 2 ['FAILED tests/e2e/tennis_scene/test_publication_failures.py::test_publication_failure_exits_nonzero_and_keeps_failure_record[single]', 'FAILED tests/integration/tennis_scene/test_match_pipeline.py::test_match_command_resumes_from_raw_edits_and_creates_inventory']"
    }
  ]
}
