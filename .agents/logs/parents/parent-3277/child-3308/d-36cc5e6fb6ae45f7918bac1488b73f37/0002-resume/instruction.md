## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261203T050654Z_48bce1f4c8bc_i3308-e011-independent-validation",
      "name": "i3308-e011-independent-validation",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 1058.659,
      "log": "[local path]",
      "log_excerpt": "                                                                         [ 92%]\ntests/unit/tennis_scene/evaluation/body_placement/test_scoring.py ...... [ 95%]\n....                                                                     [ 97%]\ntests/unit/tennis_scene/evaluation/body_placement/test_stages.py ....    [100%]\n\n============================= slowest 5 durations ==============================\n2.42s call     tests/unit/tennis_scene/test_pipeline_configuration.py::test_court_methods_and_paint_measurements_change_cache_identity\n2.29s call     tests/unit/tennis_scene/evaluation/body_placement/test_benchmark_cli.py::test_score_rejects_a_baseline_that_disagrees_with_the_release[mesh-mesh_valid_differences=1]\n1.85s call     tests/unit/tennis_scene/evaluation/body_placement/test_benchmark_cli.py::test_preregistered_test_reference_replay_and_score_use_only_matching_inputs\n1.41s call     tests/unit/tennis_scene/evaluation/body_placement/test_benchmark_cli.py::test_equivalent_baseline_allows_an_experimental_candidate\n0.48s call     tests/unit/tennis_scene/test_pipeline_configuration.py::test_person_precision_rejects_invalid_configuration[overrides3-DINO requires a CUDA device]\n============================= 184 passed in 30.64s ============================="
    }
  ]
}
