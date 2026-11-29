## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261129T044025Z_c0466d059357_2831-config-loco",
      "name": "2831-config-loco",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 410.514,
      "log": "[local path]",
      "log_excerpt": "tests/unit/tennis_scene/evaluation/ball3d/test_error_decomposition.py .. [ 32%]\n2.57s call     tests/unit/tennis_scene/evaluation/ball3d/test_error_decomposition.py::test_timing_oracle_scores_original_heldout_clock_and_never_fills_label_gaps\n2.23s call     tests/unit/tennis_scene/evaluation/ball3d/test_error_decomposition.py::test_clock_fit_recovers_signed_subframe_offsets_without_evaluation_labels"
    },
    {
      "job_id": "20261129T044025Z_ddda0fa33e39_2831-geometry-replay",
      "name": "2831-geometry-replay",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 110.298,
      "log": "[local path]",
      "log_excerpt": "Geometry elapsed 110.21 s and peak RSS 981820 KiB\ne5ec4dde763a5668a850102188f318290dff36152716a9dd2fd74c3454b3cd7f  outputs/loco-geometry-path-boundary.4cW8VE0H/inventory/result.json"
    }
  ]
}
