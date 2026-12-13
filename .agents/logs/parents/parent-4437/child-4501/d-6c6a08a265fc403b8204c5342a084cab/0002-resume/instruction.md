## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261212T155316Z_c6f1493de43a_i4501-prepush",
      "name": "i4501-prepush",
      "state": "failed",
      "exit_code": 2,
      "duration_seconds": 52.287,
      "log": "[local path]",
      "log_excerpt": "________ ERROR collecting tests/unit/utils/configuration/test_audit.py _________\nImportError while importing test module './tests/unit/utils/configuration/test_audit.py'.\nTraceback:\nE   ModuleNotFoundError: No module named 'sqlalchemy'\n______ ERROR collecting tests/unit/utils/configuration/test_contracts.py _______\nImportError while importing test module './tests/unit/utils/configuration/test_contracts.py'.\nTraceback:\nE   ModuleNotFoundError: No module named 'sqlalchemy'\nERROR tests/unit/utils/configuration/test_audit.py\nERROR tests/unit/utils/configuration/test_contracts.py\n!!!!!!!!!!!!!!!!!!! Interrupted: 2 errors during collection !!!!!!!!!!!!!!!!!!!!\n============================== 2 errors in 46.18s =============================="
    },
    {
      "job_id": "20261212T155317Z_f3b9e7006897_i4501-cpu-regression",
      "name": "i4501-cpu-regression",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 366.889,
      "log": "[local path]",
      "log_excerpt": "18.46s call     tests/integration/tasks/annotation/test_blank_benchmark.py::test_two_strategies_share_exact_inputs_but_not_progress_and_compare_usage_and_error\n10.76s call     tests/unit/tasks/annotation/test_benchmark_runner.py::test_benchmark_run_services_healthy_worker_after_another_fails\n3.66s call     tests/unit/tasks/annotation/test_production.py::test_acquisition_retry_reuses_logical_operation_and_supersedes_failure"
    },
    {
      "job_id": "20261212T155317Z_45683594ec92_i4501-cli-smoke",
      "name": "i4501-cli-smoke",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 106.147,
      "log": "[local path]",
      "log_excerpt": "Loading `train_dataloader` to estimate number of stepping batches.\n./.venv/lib/python3.11/site-packages/pytorch_lightning/utilities/_pytree.py:21: `isinstance(treespec, LeafSpec)` is deprecated, use `isinstance(treespec, TreeSpec) and treespec.is_leaf()` instead.\n./.venv/lib/python3.11/site-packages/pytorch_lightning/trainer/connectors/data_connector.py:434: The 'train_dataloader' does not have many workers which may be a bottleneck. Consider increasing the value of the `num_workers` argument` to `num_workers=11` in the `DataLoader` to improve performance.\n./.venv/lib/python3.11/site-packages/pytorch_lightning/loops/fit_loop.py:321: The number of training batches (1) is smaller than the logging interval Trainer(log_every_n_steps=50). Set a lower value for log_every_n_steps if you want to see logs for the training epoch.\n./.venv/lib/python3.11/site-packages/pytorch_lightning/trainer/connectors/data_connector.py:434: The 'val_dataloader' does not have many workers which may be a bottleneck. Consider increasing the value of the `num_workers` argument` to `num_workers=11` in the `DataLoader` to improve performance.\n./.venv/lib/python3.11/site-packages/pytorch_lightning/trainer/connectors/data_connector.py:378: You have overridden `transfer_batch_to_device` in `LightningModule` but have passed in a `LightningDataModule`. It will use the implementation from `LightningModule` instance.\n./.venv/lib/python3.11/site-packages/pytorch_lightning/utilities/data.py:79: Trying to infer the `batch_size` from an ambiguous collection. The batch size we found is 1. To avoid any miscalculations, use `self.log(..., batch_size=batch_size)`.\n`Trainer.fit` stopped: `max_epochs=1` reached.\n[ball_detection] train windows: {\"tracknet\": {\"clips\": 1, \"clips_shorter_than_window\": 0, \"frames\": 8, \"supervised_frames\": 8, \"windows\": 1, \"windows_without_supervision\": 0}}\n[ball_detection] val windows: {\"tracknet\": {\"clips\": 1, \"clips_shorter_than_window\": 0, \"frames\": 8, \"supervised_frames\": 8, \"windows\": 1, \"windows_without_supervision\": 0}}\nTraining complete. Outputs saved to [local path] steps=1 seconds=10.39"
    }
  ]
}
