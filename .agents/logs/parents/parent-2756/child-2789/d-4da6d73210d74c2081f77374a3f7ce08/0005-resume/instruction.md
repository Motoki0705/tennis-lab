## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261129T074407Z_6fcec0765cb1_tennis-scene-pytest-pr-2789",
      "name": "tennis-scene-pytest-pr-2789",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 1198.363,
      "log": "[local path]",
      "log_excerpt": "36.45s call     tests/e2e/tennis_scene/test_publication_failures.py::test_publication_failure_exits_nonzero_and_keeps_failure_record[dataset]\n34.02s call     tests/e2e/tennis_scene/test_publication_failures.py::test_publication_failure_exits_nonzero_and_keeps_failure_record[single]\n32.45s call     tests/e2e/tennis_scene/test_video_court_cli.py::test_single_clip_cli_loads_pinned_shared_geometry_or_records_failure[False]\n27.45s call     tests/unit/tennis_scene/generate_dataset/test_entrypoint.py::test_real_hydra_cli_fails_when_a_clip_fails\n27.44s call     tests/e2e/tennis_scene/test_video_court_cli.py::test_single_clip_cli_loads_pinned_shared_geometry_or_records_failure[True]"
    },
    {
      "job_id": "20261129T074407Z_064eb95d2328_tennis-scene-postgres-pr-2789",
      "name": "tennis-scene-postgres-pr-2789",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 33.186,
      "log": "[local path]",
      "log_excerpt": "plugins: cov-7.1.0, hydra-core-1.3.6, anyio-4.13.0, xdist-3.8.0\ncollected 20 items\n\ntests/integration/tennis_scene/analytics/test_geometry_postgres.py ...   [ 15%]\ntests/integration/tennis_scene/analytics/test_hitter_postgres.py .....   [ 40%]\ntests/integration/tennis_scene/analytics/test_ingest_postgres.py ....    [ 60%]\ntests/integration/tennis_scene/analytics/test_postgres.py ........       [100%]\n\n============================= 20 passed in 20.13s ==============================\nreal 28.15\nuser 11.78\nsys 1.88"
    },
    {
      "job_id": "20261129T074407Z_e0538146321a_tennis-scene-smoke-pr-2789",
      "name": "tennis-scene-smoke-pr-2789",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 156.662,
      "log": "[local path]",
      "log_excerpt": "✔ a current playback failure is still reported (0.74122ms)\nℹ fail 0"
    },
    {
      "job_id": "20261129T074407Z_77e7b5bf1db5_tennis-scene-archives-pr-2789",
      "name": "tennis-scene-archives-pr-2789",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 149.773,
      "log": "[local path]",
      "log_excerpt": "773c017370244b09ad873dc75156718b7534be62\nFrozen V4: 69 clips, 829/21341 files checked by read_v4, manifest 8e012944b1407d696a1ab1d325ae3c6b60cf26f071752510ea2fc688b031893c, 122.38s\nprojects.json: 69 clips, 4 cameras, score chain 68 links / 1 segments, SHA-256 950cf57ec383aec1899898c01b43f3fb549732c1becc0383441d24f7a73a94d0\nvideo_000/clip_000: v4/v5 index and archives, identity sidecars, original NPY parity, typed body_view_selection v1 with 4 selections, 6.81s\nvideo_000/clip_062: v4/v5 index and archives, identity sidecars, original NPY parity, typed body_view_selection v1 with 4 selections, 8.28s\nartifacts: 147.06s"
    }
  ]
}
