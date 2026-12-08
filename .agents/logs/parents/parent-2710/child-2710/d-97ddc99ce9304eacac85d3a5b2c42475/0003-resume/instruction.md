## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261201T170637Z_5afa22dcd0dd_court-weather-sun-prepush-fixed",
      "name": "court-weather-sun-prepush-fixed",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 341.75,
      "log": "[local path]",
      "log_excerpt": "\n..................                                                       [100%]\n============================= slowest 8 durations ==============================\n18.03s call     tests/integration/tasks/court_detection/test_dataset_subset.py::test_subset_cpu_train_and_exact_checkpoint_evaluation\n6.66s call     tests/integration/tasks/court_detection/test_dataset_subset.py::test_appearance_variant_changes_only_selected_training_rgb\n5.78s call     tests/integration/tasks/court_detection/test_dataset_subset.py::test_subset_preserves_order_and_supervision\n4.24s call     tests/integration/tasks/court_detection/test_dataset_subset.py::test_subset_rejects_disjoint_frames_on_the_same_trajectory\n3.33s setup    tests/integration/tasks/court_detection/test_dataset_subset.py::test_subset_rejects_disjoint_frames_on_the_same_trajectory\n3.22s setup    tests/integration/tasks/court_detection/test_dataset_subset.py::test_subset_rejects_invalid_membership[hash]\n3.21s setup    tests/integration/tasks/court_detection/test_dataset_subset.py::test_subset_rejects_invalid_membership[empty]\n3.19s setup    tests/integration/tasks/court_detection/test_dataset_subset.py::test_subset_rejects_invalid_membership[unknown]\n================== 18 passed, 7 warnings in 61.44s (0:01:01) ==================="
    }
  ]
}
