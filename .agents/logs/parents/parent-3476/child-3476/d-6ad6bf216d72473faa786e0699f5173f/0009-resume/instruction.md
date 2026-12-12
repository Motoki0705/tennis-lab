## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261212T133605Z_88e46b948c15_i3476-tensorrt-cached-dependencies",
      "name": "i3476-tensorrt-cached-dependencies",
      "state": "failed",
      "exit_code": 2,
      "duration_seconds": 65.257,
      "log": "[local path]",
      "log_excerpt": "error: Distribution `tensorrt-cu13-libs==10.14.1.48.post1 @ registry+https://pypi.org/simple` can't be installed because it is marked as `--no-build` but has no binary distribution"
    },
    {
      "job_id": "20261212T133605Z_7f4ce3c450bb_i3476-tensorrt-regressions-n2",
      "name": "i3476-tensorrt-regressions-n2",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 93.265,
      "log": "[local path]",
      "log_excerpt": "tests/e2e/tennis_scene/test_video_court_cli.py:52: AssertionError\n__ test_single_clip_cli_loads_pinned_shared_geometry_or_records_failure[True] __\n    def test_single_clip_cli_loads_pinned_shared_geometry_or_records_failure(tmp_path, monkeypatch, missing):\n        completed = subprocess.run(command, cwd=root, env={**os.environ, 'CUDA_VISIBLE_DEVICES': '', 'HYDRA_FULL_ERROR': '1'},\ntests/e2e/tennis_scene/test_video_court_cli.py:54: AssertionError\n17.34s call     tests/e2e/tennis_scene/test_video_batch_cli.py::test_cli_runs_one_video_and_exits_nonzero_for_unresolved_failure[False]\n17.11s call     tests/e2e/tennis_scene/test_video_batch_cli.py::test_cli_runs_one_video_and_exits_nonzero_for_unresolved_failure[True]\n8.86s call     tests/e2e/tennis_scene/test_video_court_cli.py::test_single_clip_cli_loads_pinned_shared_geometry_or_records_failure[False]\n8.55s call     tests/e2e/tennis_scene/test_video_court_cli.py::test_single_clip_cli_loads_pinned_shared_geometry_or_records_failure[True]\nFAILED tests/e2e/tennis_scene/test_video_court_cli.py::test_single_clip_cli_loads_pinned_shared_geometry_or_records_failure[False]\nFAILED tests/e2e/tennis_scene/test_video_court_cli.py::test_single_clip_cli_loads_pinned_shared_geometry_or_records_failure[True]\n=================== 2 failed, 181 passed in 89.23s (0:01:29) ==================="
    },
    {
      "job_id": "20261212T133605Z_e66746520fa8_i3476-tensorrt-implementation-prepush",
      "name": "i3476-tensorrt-implementation-prepush",
      "state": "failed",
      "exit_code": 2,
      "duration_seconds": 105.946,
      "log": "[local path]",
      "log_excerpt": "________ ERROR collecting tests/unit/utils/configuration/test_audit.py _________\nImportError while importing test module './tests/unit/utils/configuration/test_audit.py'.\nTraceback:\nE   ModuleNotFoundError: No module named 'sqlalchemy'\n______ ERROR collecting tests/unit/utils/configuration/test_contracts.py _______\nImportError while importing test module './tests/unit/utils/configuration/test_contracts.py'.\nTraceback:\nE   ModuleNotFoundError: No module named 'sqlalchemy'\nERROR tests/unit/utils/configuration/test_audit.py\nERROR tests/unit/utils/configuration/test_contracts.py\n!!!!!!!!!!!!!!!!!!! Interrupted: 2 errors during collection !!!!!!!!!!!!!!!!!!!!\n============================== 2 errors in 36.41s =============================="
    }
  ]
}
