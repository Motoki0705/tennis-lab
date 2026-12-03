## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261203T035427Z_5d33161c9bc7_i3300-merge-regressions",
      "name": "i3300-merge-regressions",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 2290.736,
      "log": "[local path]",
      "log_excerpt": "    failed(key[0], error)\nsrc/tennis_scene/pipeline/runtime/runner.py:188: in failed\n    raise error\n        except Exception as error:\n>           raise CpuWorkerError(f\"Could not dispatch CPU work at {task.key[0]}[local path] {error}\") from error\nE           src.tennis_scene.pipeline.runtime.cpu_workers.CpuWorkerError: Could not dispatch CPU work at clip/person_detection/cam0: Can't pickle local object 'test_separate_passes_publish_reload_and_cache_without_model_overlap.<locals>.<lambda>'\nsrc/tennis_scene/pipeline/runtime/cpu_workers.py:247: CpuWorkerError\n17.35s call     tests/integration/tennis_scene/test_video_batch.py::test_interruption_and_device_failure_stop_without_partial_markers_then_resume[failure0-True]\n17.08s call     tests/integration/tennis_scene/test_video_batch.py::test_interruption_and_device_failure_stop_without_partial_markers_then_resume[failure1-True]\n16.94s call     tests/integration/tennis_scene/test_video_batch.py::test_interruption_and_device_failure_stop_without_partial_markers_then_resume[failure2-False]\nFAILED tests/unit/tennis_scene/pipeline/components/test_person_features.py::test_separate_passes_publish_reload_and_cache_without_model_overlap\n=========== 1 failed, 261 passed, 4 deselected in 511.55s (0:08:31) ============"
    },
    {
      "job_id": "20261203T035427Z_39e7bf55961b_i3300-merge-prepush",
      "name": "i3300-merge-prepush",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 626.954,
      "log": "[local path]",
      "log_excerpt": "..............................                                           [ 59%]\ntests/unit/utils/configuration/test_audit.py ......                      [ 61%]\ntests/unit/utils/configuration/test_contracts.py ....................... [ 69%]\n.....................                                                    [ 77%]\ntests/e2e/tennis_scene/test_preflight_cli.py .                           [ 77%]\ntests/e2e/development/test_license_documents.py ........................ [ 86%]\n.......                                                                  [ 88%]\ntests/e2e/development/test_readme_layout.py ............................ [ 98%]\n.....                                                                    [100%]\n\n======================= 286 passed in 270.99s (0:04:30) ========================\nPre-push pytest exited 0 in 276.02s"
    },
    {
      "job_id": "20261203T035427Z_f9836ee8b50e_i3300-merge-declarations",
      "name": "i3300-merge-declarations",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 524.729,
      "log": "[local path]",
      "log_excerpt": "local_jobs: waiting for local resources (memory_mib: 26624 reserved + 3072 requested > 26741 limit)\nSerialized worker requests for video_000/clip_007\nSerialized worker requests for video_000/clip_022\nSerialized worker requests for video_000/clip_027\nSerialized worker requests for video_000/clip_030\nSerialized worker requests for video_000/clip_035\nSerialized worker requests for video_000/clip_037\nSerialized worker requests for video_000/clip_041\n{'standard': {'count': 98, 'largest': {'key': ('video_000/clip_007', 'court_detection/cam0'), 'type': 'SharedCourtModule', 'request_bytes': 6024904}}, 'multiview': {'count': 14, 'largest': {'key': ('video_000/clip_035', 'scene_assembly'), 'type': 'TrackedScene', 'request_bytes': 23778}}}"
    }
  ]
}
