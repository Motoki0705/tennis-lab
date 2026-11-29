## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261129T070217Z_e7cdc0d1e7c2_tennis-scene-pytest-2789",
      "name": "tennis-scene-pytest-2789",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 607.42,
      "log": "[local path]",
      "log_excerpt": "10.92s call     tests/e2e/tennis_scene/test_publication_failures.py::test_publication_failure_exits_nonzero_and_keeps_failure_record[single]\n10.75s call     tests/e2e/tennis_scene/test_publication_failures.py::test_publication_failure_exits_nonzero_and_keeps_failure_record[dataset]\n10.53s call     tests/e2e/tennis_scene/test_video_court_cli.py::test_single_clip_cli_loads_pinned_shared_geometry_or_records_failure[False]"
    },
    {
      "job_id": "20261129T070217Z_06b7c6d8620a_tennis-scene-postgres-2789",
      "name": "tennis-scene-postgres-2789",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 34.152,
      "log": "[local path]",
      "log_excerpt": "plugins: cov-7.1.0, hydra-core-1.3.6, anyio-4.13.0, xdist-3.8.0\ncollected 20 items\n\ntests/integration/tennis_scene/analytics/test_geometry_postgres.py ...   [ 15%]\ntests/integration/tennis_scene/analytics/test_hitter_postgres.py .....   [ 40%]\ntests/integration/tennis_scene/analytics/test_ingest_postgres.py ....    [ 60%]\ntests/integration/tennis_scene/analytics/test_postgres.py ........       [100%]\n\n============================= 20 passed in 20.60s ==============================\nreal 29.36\nuser 12.37\nsys 2.19"
    },
    {
      "job_id": "20261129T070421Z_f0ae3dcec319_tennis-scene-smoke-2789",
      "name": "tennis-scene-smoke-2789",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 147.541,
      "log": "[local path]",
      "log_excerpt": "✔ a current playback failure is still reported (0.435864ms)\nℹ fail 0"
    },
    {
      "job_id": "20261129T070421Z_3df5cc44362b_tennis-scene-archives-2789",
      "name": "tennis-scene-archives-2789",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 185.709,
      "log": "[local path]",
      "log_excerpt": "1f65fa642adf035ea600c9fd38644e40e6e28d5f\nFrozen V4: 69 clips, 829/21341 files checked by read_v4, manifest 8e012944b1407d696a1ab1d325ae3c6b60cf26f071752510ea2fc688b031893c, 158.65s\nprojects.json: 69 clips, 4 cameras, score chain 68 links / 1 segments, SHA-256 950cf57ec383aec1899898c01b43f3fb549732c1becc0383441d24f7a73a94d0\nvideo_000/clip_000: v4/v5 index and archives, identity sidecars, original NPY parity, typed body_view_selection v1 with 4 selections, 8.14s\nvideo_000/clip_062: v4/v5 index and archives, identity sidecars, original NPY parity, typed body_view_selection v1 with 4 selections, 5.26s\nartifacts: 183.76s"
    }
  ]
}
