## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261212T152339Z_63b0c576934e_issue-4440-postmerge-cpu",
      "name": "issue-4440-postmerge-cpu",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 67.594,
      "log": "[local path]",
      "log_excerpt": "Loading `train_dataloader` to estimate number of stepping batches.\n/home/kamimura/projects/tennis-lab/.claude/worktrees/parent-4437-issue-4440-merge-d344ba867/.venv/lib/python3.11/site-packages/pytorch_lightning/utilities/_pytree.py:21: `isinstance(treespec, LeafSpec)` is deprecated, use `isinstance(treespec, TreeSpec) and treespec.is_leaf()` instead.\n/home/kamimura/projects/tennis-lab/.claude/worktrees/parent-4437-issue-4440-merge-d344ba867/.venv/lib/python3.11/site-packages/pytorch_lightning/trainer/connectors/data_connector.py:434: The 'train_dataloader' does not have many workers which may be a bottleneck. Consider increasing the value of the `num_workers` argument` to `num_workers=11` in the `DataLoader` to improve performance.\n/home/kamimura/projects/tennis-lab/.claude/worktrees/parent-4437-issue-4440-merge-d344ba867/.venv/lib/python3.11/site-packages/pytorch_lightning/loops/fit_loop.py:321: The number of training batches (1) is smaller than the logging interval Trainer(log_every_n_steps=50). Set a lower value for log_every_n_steps if you want to see logs for the training epoch.\n/home/kamimura/projects/tennis-lab/.claude/worktrees/parent-4437-issue-4440-merge-d344ba867/.venv/lib/python3.11/site-packages/pytorch_lightning/trainer/connectors/data_connector.py:434: The 'val_dataloader' does not have many workers which may be a bottleneck. Consider increasing the value of the `num_workers` argument` to `num_workers=11` in the `DataLoader` to improve performance.\n/home/kamimura/projects/tennis-lab/.claude/worktrees/parent-4437-issue-4440-merge-d344ba867/.venv/lib/python3.11/site-packages/pytorch_lightning/trainer/connectors/data_connector.py:378: You have overridden `transfer_batch_to_device` in `LightningModule` but have passed in a `LightningDataModule`. It will use the implementation from `LightningModule` instance.\n/home/kamimura/projects/tennis-lab/.claude/worktrees/parent-4437-issue-4440-merge-d344ba867/.venv/lib/python3.11/site-packages/pytorch_lightning/utilities/data.py:79: Trying to infer the `batch_size` from an ambiguous collection. The batch size we found is 1. To avoid any miscalculations, use `self.log(..., batch_size=batch_size)`.\n`Trainer.fit` stopped: `max_epochs=1` reached.\n[ball_detection] train windows: {\"tracknet\": {\"clips\": 1, \"clips_shorter_than_window\": 0, \"frames\": 8, \"supervised_frames\": 8, \"windows\": 1, \"windows_without_supervision\": 0}}\n[ball_detection] val windows: {\"tracknet\": {\"clips\": 1, \"clips_shorter_than_window\": 0, \"frames\": 8, \"supervised_frames\": 8, \"windows\": 1, \"windows_without_supervision\": 0}}\nTraining complete. Outputs saved to [local path] steps=1 seconds=11.86"
    },
    {
      "job_id": "20261212T152339Z_26194cf686ef_issue-4440-postmerge-ci-48991085656",
      "name": "issue-4440-postmerge-ci-48991085656",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 1304.129,
      "log": "[local path]",
      "log_excerpt": "PU tests (6)\"},{\"conclusion\":\"failure\",\"databaseId\":150686256161,\"name\":\"CPU tests (7)\"},{\"conclusion\":\"failure\",\"databaseId\":150686256164,\"name\":\"CPU tests (4)\"},{\"conclusion\":\"failure\",\"databaseId\":150686256232,\"name\":\"CPU tests (2)\"},{\"conclusion\":\"failure\",\"databaseId\":150692422530,\"name\":\"Python\"}],\"status\":\"completed\",\"url\":\"https://github.com/Motoki0705/tennis-lab/actions/runs/48991085656\"}"
    }
  ]
}
