## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261212T210737Z_ebb9688da877_i4571-ci-compare",
      "name": "i4571-ci-compare",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 1341.985,
      "log": "[local path]",
      "log_excerpt": "ty.py\", \"tests/unit/tasks/event_vlm/serving/test_gateway.py\", \"tests/unit/tasks/event_vlm/serving/test_picker.py\", \"tests/unit/tasks/event_vlm/serving/test_prompt_install.py\", \"tests/unit/tasks/event_vlm/serving/test_registry.py\", \"tests/unit/tasks/event_vlm/serving/test_fidelity.py\", \"tests/unit/tasks/event_vlm/serving/test_gateway.py\", \"tests/unit/tasks/event_vlm/serving/test_picker.py\", \"tests/\nm/serving/test_gateway.py\", \"tests/unit/tasks/event_vlm/serving/test_generation.py\", \"tests/unit/tasks/event_vlm/serving/test_picker.py\", \"tests/unit/tasks/event_vlm/serving/test_prompt_install.py\", \"tests/unit/tasks/event_vlm/serving/test_registry.py\", \"tests/unit/tasks/event_vlm/serving/test_ui_comparison.py\", \"tests/unit/tasks/event_vlm/serving/test_video_chat.py\", \"tests/unit/tasks/event_vlm/s\n pose_identity = dual_sha256(pose_directory / 'manifest.json') if pose_directory else None\\n>       pose_reader = PlayerPoseStore(pose_directory) if pose_directory else None\\n                      ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^[local path]       TypeError: PlayerPoseStore.__init__() missing 1 required positional argument: 'dataset'[local path] TypeError\"}\nrson_tracking/review/test_review.py::test_retired_dependency_cannot_be_adopted_by_rehashing_the_descriptor::setup\", \"tests/unit/tasks/person_tracking/review/test_review.py::test_selection_groups_retain_raw_origins_and_never_include_gsi[False]::setup\", \"tests/unit/tasks/person_tracking/review/test_review.py::test_selection_groups_retain_raw_origins_and_never_include_gsi[True]::setup\", \"tests/unit/t"
    }
  ]
}
