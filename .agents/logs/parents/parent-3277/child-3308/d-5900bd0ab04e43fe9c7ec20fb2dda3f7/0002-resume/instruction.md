## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261203T083121Z_6983caef348f_e015-independent-validation",
      "name": "e015-independent-validation",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 923.772,
      "log": "[local path]",
      "log_excerpt": "....                                                                     [ 97%]\ntests/unit/tennis_scene/evaluation/body_placement/test_stages.py ....    [100%]\n\n============================= slowest 5 durations ==============================\n1.38s call     tests/unit/tennis_scene/test_pipeline_configuration.py::test_court_methods_and_paint_measurements_change_cache_identity\n0.84s call     tests/unit/tennis_scene/evaluation/body_placement/test_benchmark_cli.py::test_preregistered_test_reference_replay_and_score_use_only_matching_inputs\n0.79s call     tests/unit/tennis_scene/evaluation/body_placement/test_benchmark_cli.py::test_equivalent_baseline_allows_an_experimental_candidate\n0.78s call     tests/unit/tennis_scene/evaluation/body_placement/test_benchmark_cli.py::test_score_rejects_a_baseline_that_disagrees_with_the_release[mesh-mesh_valid_differences=1]\n0.32s call     tests/unit/tennis_scene/test_pipeline_configuration.py::test_people_model_selections_bind_their_own_backends[dino-rtmpose-x]\n============================= 191 passed in 17.01s =============================\n/home/kamimura/projects/tennis-lab/.claude/worktrees/parent-3277-issue-3308-e015-evaluation 9bdf7f649946b5942475cb6eb52db7cb39ac7c28 detached clean\n. dded860a3caec44aceab5609a3c1347e408f3de3 codex/parent-3277-issue-3308-e015 clean"
    },
    {
      "job_id": "20261203T083403Z_f45683be1b5d_e015-capture-placement",
      "name": "e015-capture-placement",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 297.235,
      "log": "[local path]",
      "log_excerpt": "ayer-motion-d0/evaluation-manifest.json\", \"--body-models[local path]", \"[local path]", \"--placement-overrides[local path]", \"./outputs/e015/validation.D08gk3/G90F45.json\", \"--output[local path]", \"./outputs/e015/diagnostic.RcUKpK/bundle\"]}\nreplay video_000/clip_002\nreplay video_000/clip_012\nreplay video_000/clip_022\nreplay video_000/clip_023\nreplay video_000/clip_024\nreplay video_000/clip_029\nreplay video_000/clip_032\nreplay video_000/clip_033\nreplay video_000/clip_045\nreplay video_000/clip_047\nreplay video_000/clip_063"
    }
  ]
}
