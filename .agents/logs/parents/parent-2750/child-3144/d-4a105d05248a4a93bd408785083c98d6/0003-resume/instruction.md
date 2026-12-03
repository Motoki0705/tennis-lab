## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261202T114026Z_975aa76bcbce_i3144-assemble-verify-measure",
      "name": "i3144-assemble-verify-measure",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 5800.094,
      "log": "[local path]",
      "log_excerpt": " [y/N] [transformers] You are using a model of type `llava_onevision2_5` to instantiate a model of type ``. This may be expected if you are loading a checkpoint that shares a subset of the architecture (e.g., loading a `sam2_video` checkpoint into `Sam2Model`), but is otherwise not supported and can yield errors. Please verify that the checkpoint is compatible with the model you are instantiating.\n[transformers] You are using a model of type `lfm3_vl` to instantiate a model of type ``. This may be expected if you are loading a checkpoint that shares a subset of the architecture (e.g., loading a `sam2_video` checkpoint into `Sam2Model`), but is otherwise not supported and can yield errors. Please verify that the checkpoint is compatible with the model you are instantiating."
    },
    {
      "job_id": "20261202T114124Z_1f1633de1781_i3144-event-vlm-regression-overlay",
      "name": "i3144-event-vlm-regression-overlay",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 1320.008,
      "log": "[local path]",
      "log_excerpt": "5.73s call     tests/unit/tasks/base/annotation/test_screening.py::test_standard_detail_sampling_finalizes_at_fractional_frame_steps[0.0-29.97fps]\n5.55s call     tests/unit/tasks/base/annotation/test_screening.py::test_preview_accepts_duplicate_exclusion_with_verified_acquisition[prepare-reason]\n5.49s call     tests/unit/tasks/base/annotation/test_screening.py::test_preview_accepts_duplicate_exclusion_with_verified_acquisition[prepare-wrong_source]\n5.46s call     tests/unit/tasks/base/annotation/test_screening.py::test_preview_accepts_duplicate_exclusion_with_verified_acquisition[prepare-None]\n5.42s call     tests/unit/tasks/base/annotation/test_screening.py::test_preview_accepts_duplicate_exclusion_with_verified_acquisition[acquire-None]\n5.31s call     tests/unit/tasks/base/annotation/test_learning.py::test_parallel_candidates_cannot_overwrite_newer_adopted_model\n5.30s call     tests/unit/tasks/base/annotation/test_screening.py::test_preview_accepts_duplicate_exclusion_with_verified_acquisition[prepare-missing_acquisition]\n5.20s call     tests/unit/tasks/base/annotation/test_screening.py::test_unsuccessful_restore_keeps_controller_ready_with_retained_jpegs[different_content]\n5.18s call     tests/unit/tasks/base/annotation/test_execution.py::test_queued_capacity_wait_reuses_unexecuted_request[pss]\n5.12s call     tests/unit/tasks/base/annotation/test_learning.py::test_registration_replay_and_two_generations_preserve_campaign_pin\n4.83s call     tests/unit/tasks/base/annotation/test_execution.py::test_queued_capacity_wait_does_not_retry_stop_or_cancel[resource_cancel]\n================ 822 passed, 12 deselected in 873.86s (0:14:33) ================"
    },
    {
      "job_id": "20261202T114124Z_60b1a3597deb_i3144-reproduce-vfr-accepted-clip",
      "name": "i3144-reproduce-vfr-accepted-clip",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 5844.45,
      "log": "[local path]",
      "log_excerpt": "local_jobs: waiting for local resources (cpu_slots: 10 reserved + 2 requested > 10 limit)\nlocal_jobs: waiting for local resources (cpu_slots: 9 reserved + 2 requested > 10 limit)\nlocal_jobs: waiting for local resources (cpu_slots: 10 reserved + 2 requested > 10 limit)\nlocal_jobs: waiting for local resources (cpu_slots: 9 reserved + 2 requested > 10 limit)\nlocal_jobs: waiting for local resources (cpu_slots: 10 reserved + 2 requested > 10 limit)\nlocal_jobs: waiting for local resources (cpu_slots: 9 reserved + 2 requested > 10 limit)\nlocal_jobs: waiting for local resources (cpu_slots: 10 reserved + 2 requested > 10 limit)\nlocal_jobs: waiting for local resources (cpu_slots: 9 reserved + 2 requested > 10 limit)\nlocal_jobs: waiting for local resources (cpu_slots: 10 reserved + 2 requested > 10 limit)\nlocal_jobs: waiting for local resources (cpu_slots: 9 reserved + 2 requested > 10 limit)\ntrain 1/1 windows=15\nd912fb38fc519cf09fd491d0525b84ad3c3e5f5923d23b8984d0f791d71137d5  outputs/event_vlm/sft-v1/web-vfr-repro/manifest.json"
    }
  ]
}
