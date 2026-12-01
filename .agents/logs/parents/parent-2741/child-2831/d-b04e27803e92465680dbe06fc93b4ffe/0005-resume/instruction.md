## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261129T051515Z_a25cc34d06ea_2831-major-regression",
      "name": "2831-major-regression",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 263.176,
      "log": "[local path]",
      "log_excerpt": "tests/unit/tennis_scene/evaluation/ball3d/test_error_decomposition.py .. [ 26%]\n1.23s call     tests/unit/tennis_scene/evaluation/ball3d/test_error_decomposition.py::test_timing_oracle_scores_original_heldout_clock_and_never_fills_label_gaps\n0.91s call     tests/unit/tennis_scene/evaluation/ball3d/test_error_decomposition.py::test_clock_fit_recovers_signed_subframe_offsets_without_evaluation_labels"
    },
    {
      "job_id": "20261129T051515Z_530e0994f099_2831-major-geometry",
      "name": "2831-major-geometry",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 58.867,
      "log": "[local path]",
      "log_excerpt": "Geometry elapsed 58.54 s and peak RSS 991884 KiB\ne5ec4dde763a5668a850102188f318290dff36152716a9dd2fd74c3454b3cd7f  outputs/loco-geometry-major-review.hkGo9v8d/inventory/result.json"
    }
  ]
}
